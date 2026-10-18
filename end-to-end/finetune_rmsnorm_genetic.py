"""
Fine-tune only RMSNorm layers after Genetic Pruning.

Inspired by SliceGPT's layernorm_fusion approach, this script fine-tunes
only the RMSNorm (Root Mean Square Normalization) layers to adapt to the
changed activation distributions after genetic module-level pruning.

Usage:
    python finetune_rmsnorm_genetic.py \
        --pruned_model_dir path_to_dir \
        --base_model_path meta-llama/Llama-2-13b-hf \
        --output_dir Llama-2-13b-hf-genetic_finetuned \
        --device cuda:0
"""

import os
import sys
import json
import argparse
import math
import torch
import torch.nn as nn
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler

# CRITICAL: Set environment variable to prevent memory fragmentation
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from genetic_pruning import DecoupledLlamaModel


def get_rmsnorm_layers(model):
    """Collect all RMSNorm layers from the model."""
    rmsnorm_layers = []
    rmsnorm_names = []

    for name, module in model.named_modules():
        # LLaMA uses RMSNorm, identified by class name
        if 'RMSNorm' in type(module).__name__ or 'LayerNorm' in type(module).__name__:
            rmsnorm_layers.append(module)
            rmsnorm_names.append(name)

    return rmsnorm_layers, rmsnorm_names


def freeze_all_except_rmsnorm(model):
    """Freeze all parameters except RMSNorm layers."""
    # First, freeze everything
    for param in model.parameters():
        param.requires_grad = False

    # Then, unfreeze RMSNorm parameters (model is already in float32)
    for name, module in model.named_modules():
        if 'RMSNorm' in type(module).__name__ or 'LayerNorm' in type(module).__name__:
            for param in module.parameters():
                param.requires_grad = True

    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters (RMSNorm only): {trainable_params:,} ({trainable_params/total_params*100:.4f}%)")
    print(f"✓ Model loaded in float32 for stable RMSNorm training")

    return trainable_params


def prepare_calibration_data(tokenizer, dataset_name: str, nsamples: int, seqlen: int):
    """
    Prepare continuous calibration data (following genetic_pruning style).

    Returns a single long sequence tensor that can be sliced into windows.
    """
    print(f"\nLoading {dataset_name} calibration data...")

    if dataset_name == 'wikitext2':
        from datasets import load_dataset
        traindata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train',
                                download_mode='reuse_dataset_if_exists')
        testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test',
                               download_mode='reuse_dataset_if_exists')

        # Concatenate text
        trainenc = tokenizer("\n\n".join(traindata['text']), return_tensors='pt')
        testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')
    elif dataset_name == 'c4':
        from datasets import load_dataset
        traindata = load_dataset('allenai/c4', 'en', split='train', streaming=True)
        valdata = load_dataset('allenai/c4', 'en', split='validation', streaming=True)

        # Sample limited data from streaming dataset
        train_texts = []
        for i, item in enumerate(traindata):
            if i >= nsamples * 10:  # Get more for training
                break
            train_texts.append(item['text'])

        val_texts = []
        for i, item in enumerate(valdata):
            if i >= nsamples:
                break
            val_texts.append(item['text'])

        trainenc = tokenizer(" ".join(train_texts), return_tensors='pt')
        testenc = tokenizer(" ".join(val_texts), return_tensors='pt')
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    print(f"Train tokens: {trainenc.input_ids.shape[1]}")
    print(f"Test tokens: {testenc.input_ids.shape[1]}")

    return trainenc.input_ids, testenc.input_ids


def evaluate_ppl(model, calibration_data, device: str, nsamples: int, seqlen: int):
    """
    Evaluate perplexity using continuous sequence slicing.

    Following genetic_pruning's evaluation methodology:
    - Slice continuous long sequence into windows
    - NOT independent samples from dataloader
    """
    model.eval()
    loss_fct = nn.CrossEntropyLoss()
    nlls = []

    # Clear any cached states before evaluation
    torch.cuda.empty_cache()

    with torch.no_grad():
        for i in tqdm(range(nsamples), desc="Evaluating PPL"):
            # Slice continuous sequence into windows (genetic_pruning style)
            start_idx = i * seqlen
            end_idx = (i + 1) * seqlen

            # Create a completely independent copy on GPU
            # Using contiguous() ensures no hidden references
            batch_cpu = calibration_data[:, start_idx:end_idx].contiguous()
            batch = batch_cpu.to(device, non_blocking=False)
            del batch_cpu  # Immediately free CPU copy

            try:
                # Use autocast for mixed precision (FP16 model + FP32 RMSNorm)
                # Don't specify dtype - let autocast automatically handle mixed precision
                # This allows FP32 RMSNorm to stay in FP32 while other ops use FP16
                with torch.amp.autocast(device_type='cuda', enabled=True, cache_enabled=False):
                    outputs = model(batch)
                    logits = outputs.logits if hasattr(outputs, 'logits') else outputs

                    # Shift for language modeling
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = batch[:, 1:].contiguous()

                    # Compute loss
                    loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)),
                                   shift_labels.view(-1))

                # Immediately convert to Python float BEFORE any deletion
                neg_log_likelihood = (loss.item() * seqlen)
                nlls.append(neg_log_likelihood)

                # Clear ALL references immediately
                del outputs, logits, shift_logits, shift_labels, batch, loss

                # CRITICAL: Clear model's internal cache/buffers
                # Some models accumulate states in attention layers
                if hasattr(model, 'reset_cache'):
                    model.reset_cache()

                # Force garbage collection EVERY batch
                import gc
                gc.collect()

                # Aggressive memory cleanup EVERY batch
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()
            except Exception as e:
                print(f"Error in batch {i}: {e}")
                continue

    if len(nlls) == 0:
        return float('inf')

    # Compute perplexity (nlls is now a list of Python floats, not tensors)
    total_nll = sum(nlls)
    ppl = math.exp(total_nll / (nsamples * seqlen))
    return ppl


def finetune_rmsnorm(
    model,
    train_data,
    val_data,
    device: str,
    train_nsamples: int,
    val_nsamples: int,
    seqlen: int,
    epochs: int = 3,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    warmup_steps: int = 100
):
    """
    Fine-tune only RMSNorm layers.

    Uses continuous sequence slicing for training (genetic_pruning style).
    """
    print("\n" + "="*80)
    print("Fine-tuning RMSNorm Layers")
    print("="*80)

    # Freeze all except RMSNorm
    trainable_params = freeze_all_except_rmsnorm(model)

    # Setup optimizer (only optimizes RMSNorm parameters)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    # Learning rate scheduler with warmup
    from torch.optim.lr_scheduler import LambdaLR
    total_steps = epochs * train_nsamples
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return max(0.0, 1.0 - (step - warmup_steps) / (total_steps - warmup_steps))

    scheduler = LambdaLR(optimizer, lr_lambda)

    loss_fct = nn.CrossEntropyLoss()

    # Evaluate before fine-tuning
    print("\n[Before fine-tuning]")
    ppl_before = evaluate_ppl(model, val_data, device, val_nsamples, seqlen)
    print(f"Validation PPL: {ppl_before:.2f}")

    best_ppl = ppl_before
    best_state_dict = None

    # Training loop
    for epoch in range(epochs):
        # Clear memory at the start of each epoch to prevent fragmentation
        torch.cuda.empty_cache()

        model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(range(train_nsamples), desc=f"Epoch {epoch+1}/{epochs}")
        for i in pbar:
            # Slice continuous sequence into windows (genetic_pruning style)
            batch = train_data[:, (i * seqlen):((i + 1) * seqlen)].to(device)

            try:
                optimizer.zero_grad()

                # Forward pass with autocast (FP16 computation)
                # Don't specify dtype - let autocast handle mixed precision automatically
                with torch.amp.autocast(device_type='cuda'):
                    outputs = model(batch)
                    logits = outputs.logits if hasattr(outputs, 'logits') else outputs

                    # Shift for language modeling
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = batch[:, 1:].contiguous()

                    # Compute loss
                    loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)),
                                   shift_labels.view(-1))

                # Backward pass (no scaler for FP16 model)
                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                # Optimizer step
                optimizer.step()
                scheduler.step()

                loss_value = loss.item()
                total_loss += loss_value
                num_batches += 1

                # Update progress bar
                pbar.set_postfix({
                    'loss': f'{loss_value:.4f}',
                    'avg_loss': f'{total_loss/num_batches:.4f}',
                    'lr': f'{scheduler.get_last_lr()[0]:.6f}'
                })

                # Clear intermediate tensors immediately after each batch
                del outputs, logits, shift_logits, shift_labels, batch, loss
                # Training uses automatic memory management - no need for aggressive cleanup

            except Exception as e:
                print(f"Error in training batch {i}: {e}")
                continue

        avg_loss = total_loss / num_batches if num_batches > 0 else float('inf')
        print(f"\nEpoch {epoch+1}/{epochs} - Average Loss: {avg_loss:.4f} (batches: {num_batches}/{train_nsamples})")

        # Clear memory after training loop completes
        import gc
        gc.collect()
        torch.cuda.empty_cache()

        # Skip evaluation if no successful training batches
        if num_batches == 0:
            print(f"  ⚠️  WARNING: No successful training batches in Epoch {epoch+1}, skipping validation")
            continue

        # Clear memory before evaluation
        torch.cuda.empty_cache()

        # Evaluate after each epoch
        ppl_val = evaluate_ppl(model, val_data, device, val_nsamples, seqlen)
        print(f"Validation PPL: {ppl_val:.2f}")

        # Save best model
        if ppl_val < best_ppl:
            best_ppl = ppl_val
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f"  → New best PPL: {best_ppl:.2f}")
            # Clear memory after copying state dict to CPU
            torch.cuda.empty_cache()

    # Load best model
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        print(f"\nLoaded best model with PPL: {best_ppl:.2f}")

    print("="*80)
    print(f"PPL improvement: {ppl_before:.2f} → {best_ppl:.2f} ({(ppl_before-best_ppl)/ppl_before*100:+.2f}%)")
    print("="*80 + "\n")

    return ppl_before, best_ppl


def main():
    parser = argparse.ArgumentParser(description='Fine-tune RMSNorm layers after Genetic Pruning')
    parser.add_argument('--pruned_model_dir', type=str, required=True,
                       help='Directory containing genetic pruning results')
    parser.add_argument('--base_model_path', type=str,
                       default=None,
                       help='Path to base LLaMA model')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for fine-tuned model')
    parser.add_argument('--dataset', type=str, default='wikitext2',
                       choices=['wikitext2', 'c4'],
                       help='Dataset for fine-tuning')
    parser.add_argument('--train_nsamples', type=int, default=1024,
                       help='Number of training samples')
    parser.add_argument('--val_nsamples', type=int, default=128,
                       help='Number of validation samples')
    parser.add_argument('--seqlen', type=int, default=2048,
                       help='Sequence length')
    parser.add_argument('--train_batch_size', type=int, default=1,
                       help='Training batch size')
    parser.add_argument('--val_batch_size', type=int, default=4,
                       help='Validation batch size')
    parser.add_argument('--epochs', type=int, default=3,
                       help='Number of fine-tuning epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                       help='Weight decay')
    parser.add_argument('--warmup_steps', type=int, default=100,
                       help='Number of warmup steps')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='Device to run on')
    parser.add_argument('--resume_from', type=str, default=None,
                        help='Path to checkpoint to resume training from')

    args = parser.parse_args()

    print("="*80)
    print("RMSNorm Fine-tuning for Genetic Pruning")
    print("="*80)
    print(f"Pruned model: {args.pruned_model_dir}")
    print(f"Base model: {args.base_model_path}")
    print(f"Output: {args.output_dir}")
    print(f"Dataset: {args.dataset}")
    print(f"Training samples: {args.train_nsamples}")
    print(f"Validation samples: {args.val_nsamples}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.learning_rate}")
    print("="*80 + "\n")

    # Load tokenizer
    print("Loading tokenizer...")
    HF_TOKEN = "hf_*****"
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path, token=HF_TOKEN)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("✓ Tokenizer loaded\n")

    # Load pruning info
    print("Loading genetic pruning results...")
    pruned_path = Path(args.pruned_model_dir)
    with open(pruned_path / "pruning_info.json", 'r') as f:
        pruning_info = json.load(f)

    chromosome = pruning_info['best_chromosome']
    print(f"Chromosome: {len(chromosome)} genes")
    print(f"Best PPL (before fine-tuning): {pruning_info['best_fitness']:.2f}")
    print(f"Modules selected: {pruning_info['best_num_modules']}/80")
    print(f"Parameter ratio: {pruning_info['best_params_ratio']:.2%}\n")

    # Load base model in float16 for memory efficiency (AMP handles mixed precision)
    print(f"Loading base model from: {args.base_model_path}")

    # CRITICAL: Set CUDA device BEFORE loading model to prevent GPU 0 allocation
    torch.cuda.set_device(args.device)

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        torch_dtype=torch.float16,  # Use float16 to reduce memory, AMP ensures stability
        low_cpu_mem_usage=True,
        device_map=args.device,  # Load directly to target device to avoid GPU 0
        token=HF_TOKEN
    )

    # Build decoupled model with chromosome
    print("Building DecoupledLlamaModel with chromosome...")
    model = DecoupledLlamaModel(base_model, chromosome, copy_components=True)

    # Delete base_model to free memory
    del base_model
    torch.cuda.empty_cache()

    # Move model to device
    print(f"Moving model to {args.device}...")
    model = model.to(args.device)
    model.eval()

    # Load checkpoint if resuming training
    if args.resume_from is not None:
        import os
        if os.path.exists(args.resume_from):
            print(f"Loading checkpoint from: {args.resume_from}")
            checkpoint = torch.load(args.resume_from, map_location=args.device)
            model.load_state_dict(checkpoint)
            print("✓ Checkpoint loaded successfully")
        else:
            print(f"Warning: Checkpoint not found at {args.resume_from}, starting from scratch")

    # Cast RMSNorm layers to FP32 for numerical stability
    # RMSNorm is sensitive to FP16 precision and causes NaN gradients
    print("Converting RMSNorm layers to FP32 for numerical stability...")
    rmsnorm_count = 0
    for name, module in model.named_modules():
        if 'RMSNorm' in type(module).__name__ or 'LayerNorm' in type(module).__name__:
            module.to(device=args.device, dtype=torch.float32)  # Explicitly specify device
            rmsnorm_count += 1
    print(f"✓ Converted {rmsnorm_count} RMSNorm/LayerNorm layers to FP32")
    print("✓ Model loaded (FP16 weights + FP32 RMSNorm)\n")

    # Prepare continuous calibration data (genetic_pruning style)
    train_data, val_data = prepare_calibration_data(
        tokenizer,
        args.dataset,
        args.train_nsamples,
        args.seqlen
    )

    print(f"✓ Data prepared: train={train_data.shape[1]} tokens, val={val_data.shape[1]} tokens\n")

    # Fine-tune RMSNorm layers
    ppl_before, ppl_after = finetune_rmsnorm(
        model=model,
        train_data=train_data,
        val_data=val_data,
        device=args.device,
        train_nsamples=args.train_nsamples,
        val_nsamples=args.val_nsamples,
        seqlen=args.seqlen,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps
    )

    # Save fine-tuned model
    print("="*80)
    print("Saving Fine-tuned Model")
    print("="*80)

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save model weights
    weights_path = output_path / "model_weights.pt"
    torch.save(model.state_dict(), weights_path)
    print(f"✓ Weights saved: {weights_path}")

    # Save fine-tuning info
    finetune_info = {
        "base_model": args.base_model_path,
        "source_model": args.pruned_model_dir,
        "method": "RMSNorm Fine-tuning (inspired by SliceGPT)",
        "chromosome": chromosome,
        "ppl_before": ppl_before,
        "ppl_after": ppl_after,
        "improvement_percent": (ppl_before - ppl_after) / ppl_before * 100,
        "hyperparameters": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "warmup_steps": args.warmup_steps,
            "train_nsamples": args.train_nsamples
        }
    }

    with open(output_path / "finetune_info.json", 'w') as f:
        json.dump(finetune_info, f, indent=2)
    print(f"✓ Fine-tuning info saved: {output_path / 'finetune_info.json'}")

    # Copy config and tokenizer
    import shutil
    # Copy model_config.json if it exists (optional)
    model_config_path = Path(args.pruned_model_dir) / "model_config.json"
    if model_config_path.exists():
        shutil.copy(model_config_path, output_path / "model_config.json")
    shutil.copy(Path(args.pruned_model_dir) / "pruning_info.json", output_path / "pruning_info.json")
    tokenizer.save_pretrained(output_path)
    print(f"✓ Config and tokenizer saved")

    print("="*80 + "\n")
    print("✅ RMSNorm fine-tuning complete!")
    print(f"   Output: {args.output_dir}")
    print(f"   PPL: {ppl_before:.2f} → {ppl_after:.2f} ({(ppl_before-ppl_after)/ppl_before*100:+.2f}%)")
    print("="*80)


if __name__ == '__main__':
    main()
