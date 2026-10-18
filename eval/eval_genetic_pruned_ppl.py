"""
Evaluate perplexity of Genetic Algorithm-pruned models.
Loads DecoupledLlamaModel with selected Attention-FFN modules.
"""

from transformers import AutoTokenizer, AutoModelForCausalLM, LlamaConfig
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
import random
import argparse
from datasets import load_dataset
import sys
import os
import json
from pathlib import Path

# Add path for genetic pruning modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'end-to-end'))
from genetic_pruning import DecoupledLlamaModel


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)


def get_wikitext2(nsamples, seed, seqlen, tokenizer):
    """Load WikiText2 dataset."""
    from datasets import load_dataset

    traindata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')

    trainenc = tokenizer("\n\n".join(traindata['text']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    return trainloader, testenc


def get_c4(nsamples, seed, seqlen, tokenizer):
    """Load C4 dataset."""
    from datasets import load_dataset

    traindata = load_dataset(
        'allenai/c4',
        data_files={'train': 'en/c4-train.00000-of-01024.json.gz'},
        split='train'
    )

    # Tokenize
    trainloader = []
    for i in range(nsamples):
        trainenc = tokenizer(traindata[i]['text'], return_tensors='pt',
                           max_length=seqlen, truncation=True, padding='max_length')
        trainloader.append(trainenc.input_ids)

    # For test, use a different subset
    testdata = load_dataset(
        'allenai/c4',
        data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'},
        split='validation'
    )

    # Concatenate test samples
    test_samples = []
    for i in range(min(100, len(testdata))):
        test_samples.append(tokenizer(testdata[i]['text'], return_tensors='pt').input_ids)

    testenc = torch.cat(test_samples, dim=1)

    return trainloader, {'input_ids': testenc}


@torch.no_grad()
def evaluate_perplexity(model, input_tok, seqlen, device):
    """Evaluate perplexity."""
    print("Evaluating perplexity...")

    # Split long sequence into nsamples chunks
    nsamples = input_tok.numel() // seqlen
    input_tok = input_tok[0, :(seqlen * nsamples)].view(nsamples, seqlen)

    print(f"  Total tokens: {input_tok.numel()}, nsamples: {nsamples}, seqlen: {seqlen}")

    loss_fct = torch.nn.CrossEntropyLoss().to(device)
    acc_loss = 0.0
    progress = tqdm(range(nsamples))

    for ii in progress:
        input = input_tok[ii, :].to(device).view(1, -1)
        output = model(input,
                      use_cache=False,
                      output_hidden_states=False,
                      output_attentions=False)

        # Handle different output formats
        if hasattr(output, 'logits'):
            logits = output.logits
        else:
            logits = output

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input[:, 1:]
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)),
                       shift_labels.view(-1))
        acc_loss += loss.item()

        # Diagnostic info for first few samples
        if ii < 3:
            print(f"\n  Sample {ii}:")
            print(f"    Loss: {loss.item():.4f}")
            print(f"    Logits shape: {shift_logits.shape}")
            print(f"    Logits stats: mean={shift_logits.float().mean().item():.4f}, std={shift_logits.float().std().item():.4f}")

            # Check top-1 accuracy
            preds = shift_logits.argmax(dim=-1)
            labels = shift_labels
            correct = (preds == labels).float().mean().item()
            print(f"    Top-1 accuracy: {correct*100:.2f}%")

            # Check for NaN/Inf
            if torch.isnan(shift_logits).any():
                print(f"    ⚠️  NaN in logits!")
            if torch.isinf(shift_logits).any():
                print(f"    ⚠️  Inf in logits!")

        progress.set_description(f"avg_loss = {acc_loss/(ii+1):.4f}")

    avg_loss = acc_loss / nsamples
    ppl = torch.exp(torch.tensor(avg_loss)).item()

    print(f"\n  Final avg_loss: {avg_loss:.4f}")
    print(f"  Perplexity: {ppl:.4f}")

    return ppl


def main():
    parser = argparse.ArgumentParser(description="Evaluate Genetic Algorithm-pruned model perplexity")
    parser.add_argument('--model', type=str, required=True,
                        help='Path to pruned model directory')
    parser.add_argument('--dataset', type=str, default='wikitext2', choices=['wikitext2', 'c4'],
                        help='Dataset to evaluate on')
    parser.add_argument('--ctx_len', type=int, default=4096,
                        help='Context length for evaluation')
    parser.add_argument('--nsamples', type=int, default=128,
                        help='Number of samples for evaluation')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--cache_dir', type=str, default=None,
                        help='Cache directory for tokenizer')
    parser.add_argument('--dtype', type=str, default='bfloat16', choices=['bfloat16', 'float16', 'float32'],
                        help='Model dtype for evaluation')

    args = parser.parse_args()

    seed_everything(args.seed)

    print("="*80)
    print("Genetic Algorithm-Pruned Model Perplexity Evaluation")
    print("="*80)
    print(f"Model: {args.model}")
    print(f"Dataset: {args.dataset}")
    print(f"Context length: {args.ctx_len}")
    print(f"Number of samples: {args.nsamples}")
    print(f"Data type: {args.dtype}")
    print("="*80)

    # Load model and tokenizer
    print("\nLoading model and tokenizer...")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        use_fast=False,
        cache_dir=args.cache_dir
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load pruning info
    pruning_info_path = Path(args.model) / "pruning_info.json"
    if not pruning_info_path.exists():
        raise FileNotFoundError(f"pruning_info.json not found in {args.model}")

    with open(pruning_info_path, 'r') as f:
        pruning_info = json.load(f)

    print(f"\n✓ Loaded pruning_info.json")
    print(f"  Pruning method: {pruning_info.get('pruning_method', 'Unknown')}")
    print(f"  Population size: {pruning_info.get('population_size', 'N/A')}")
    print(f"  Max generations: {pruning_info.get('max_generations', 'N/A')}")
    print(f"  Best fitness (PPL): {pruning_info.get('best_fitness', 'N/A'):.2f}")
    print(f"  Best params ratio: {pruning_info.get('best_params_ratio', 'N/A'):.2%}")
    print(f"  Best num modules: {pruning_info.get('best_num_modules', 'N/A')}")

    # Get best chromosome
    best_chromosome = pruning_info.get('best_chromosome', None)
    if best_chromosome is None:
        raise ValueError("best_chromosome not found in pruning_info.json")

    print(f"\n  Best chromosome (first 20 bits): {best_chromosome[:20]}...")
    print(f"  Total modules selected: {sum(best_chromosome)}/{len(best_chromosome)}")

    # Get base model path from pruning_info
    base_model_path = pruning_info.get('base_model', None)
    if base_model_path is None:
        # Fallback: try to find in model_config.json
        model_config_path = Path(args.model) / "model_config.json"
        if model_config_path.exists():
            with open(model_config_path, 'r') as f:
                model_config = json.load(f)
                base_model_path = model_config.get('base_model', None)

    if base_model_path is None:
        raise ValueError("Cannot find base_model in pruning_info.json or model_config.json")

    print(f"\n  Base model: {base_model_path}")

    # Load original model
    print("\nLoading original model structure...")

    # Determine dtype
    if args.dtype == 'float16':
        dtype = torch.float16
    elif args.dtype == 'bfloat16':
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    # Load base model from original model path
    original_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,  # Use base model path, not args.model
        torch_dtype=dtype,
        device_map="cpu",  # Load to CPU first
        cache_dir=args.cache_dir
    )

    print(f"✓ Original model loaded")
    total_params = sum(p.numel() for p in original_model.parameters())
    print(f"  Total parameters: {total_params / 1e9:.2f}B")

    # Build DecoupledLlamaModel with best chromosome
    print("\nBuilding DecoupledLlamaModel with best chromosome...")
    model = DecoupledLlamaModel(original_model, best_chromosome)

    # Move to device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    print(f"✓ DecoupledLlamaModel built and moved to {device}")
    pruned_params = sum(p.numel() for p in model.parameters())
    print(f"  Selected modules: {model.num_selected_modules}/{len(best_chromosome)}")
    print(f"  Pruned parameters: {pruned_params / 1e9:.2f}B ({pruned_params/total_params:.2%})")

    # Show selected module path
    print(f"\n  Selected module path (first 20):")
    path = []
    for i, selected in enumerate(best_chromosome):
        if selected:
            layer_idx = i // 2
            module_type = 'A' if i % 2 == 0 else 'F'
            path.append(f"{module_type}{layer_idx}")
    print(f"    {' → '.join(path[:20])}" + (" → ..." if len(path) > 20 else ""))

    # Test forward pass
    print(f"\n  🔍 Testing forward pass...")
    test_input = torch.randint(0, 1000, (1, 10)).to(device)
    with torch.no_grad():
        try:
            test_output = model(test_input)
            if hasattr(test_output, 'logits'):
                logits = test_output.logits
            else:
                logits = test_output
            print(f"    ✓ Forward pass successful")
            print(f"    Input shape: {test_input.shape}")
            print(f"    Output logits shape: {logits.shape}")
            print(f"    Logits stats: mean={logits.float().mean().item():.4f}, std={logits.float().std().item():.4f}")

            # Check for NaN/Inf
            if torch.isnan(logits).any():
                print(f"    ⚠️  WARNING: Output contains NaN!")
            if torch.isinf(logits).any():
                print(f"    ⚠️  WARNING: Output contains Inf!")

        except Exception as e:
            print(f"    ❌ Forward pass failed: {e}")
            raise

    # Load test data
    print(f"\nLoading {args.dataset} dataset...")
    if args.dataset == 'wikitext2':
        trainloader, testenc = get_wikitext2(
            nsamples=args.nsamples,
            seed=args.seed,
            seqlen=args.ctx_len,
            tokenizer=tokenizer
        )
        input_tok = testenc['input_ids']
    elif args.dataset == 'c4':
        trainloader, testenc = get_c4(
            nsamples=args.nsamples,
            seed=args.seed,
            seqlen=args.ctx_len,
            tokenizer=tokenizer
        )
        input_tok = testenc['input_ids']
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    print(f"✓ Dataset loaded: {input_tok.shape[1]:,} tokens")

    # Evaluate perplexity
    ppl = evaluate_perplexity(model, input_tok, args.ctx_len, device)

    print("\n" + "="*80)
    print("Results")
    print("="*80)
    print(f"Model: {args.model}")
    print(f"Dataset: {args.dataset}")
    print(f"Perplexity: {ppl:.4f}")
    print(f"Modules selected: {sum(best_chromosome)}/{len(best_chromosome)} ({sum(best_chromosome)/len(best_chromosome):.1%})")
    print(f"Parameters ratio: {pruned_params/total_params:.2%}")
    print("="*80)


if __name__ == "__main__":
    main()
