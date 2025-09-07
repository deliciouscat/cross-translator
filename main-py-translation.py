"""
Main script for training and evaluating the Dual BERT Translation Model
"""

import torch
from torch.utils.data import DataLoader
import argparse
import json
from pathlib import Path
from typing import List, Tuple, Optional

# Import from translate_trainer.py
from translate_trainer import (
    DualBERTTranslator,
    MultiBERTTranslator,
    TranslationDataset,
    MultilingualTranslationDataset,
    train_model,
    train_multilingual_model
)


def load_translation_data(data_path: str) -> Tuple[List[str], List[str]]:
    """
    Load translation dataset from file
    
    Args:
        data_path: Path to JSON file containing parallel sentences
        
    Returns:
        Tuple of (source_texts, target_texts)
    """
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    source_texts = [item['source'] for item in data]
    target_texts = [item['target'] for item in data]
    
    return source_texts, target_texts


def evaluate_model(
    model: DualBERTTranslator,
    eval_loader: DataLoader,
    device: str = 'cuda'
) -> float:
    """
    Evaluate model on validation set
    
    Args:
        model: Translation model
        eval_loader: Validation data loader
        device: Device to run evaluation on
        
    Returns:
        Average loss on validation set
    """
    model.eval()
    model = model.to(device)
    
    criterion = torch.nn.CrossEntropyLoss(
        ignore_index=model.target_tokenizer.pad_token_id
    )
    
    total_loss = 0
    with torch.no_grad():
        for batch in eval_loader:
            source_ids = batch['source_ids'].to(device)
            source_mask = batch['source_mask'].to(device)
            target_ids = batch['target_ids'].to(device)
            target_mask = batch['target_mask'].to(device)
            
            # Shift target for evaluation
            target_input = target_ids[:, :-1]
            target_output = target_ids[:, 1:]
            target_mask_input = target_mask[:, :-1]
            
            # Forward pass
            logits, _ = model(source_ids, source_mask, target_input, target_mask_input)
            
            # Calculate loss
            loss = criterion(
                logits.reshape(-1, logits.size(-1)), 
                target_output.reshape(-1)
            )
            
            total_loss += loss.item()
    
    avg_loss = total_loss / len(eval_loader)
    return avg_loss


def translate_sentences(
    model: DualBERTTranslator,
    sentences: List[str],
    device: str = 'cuda',
    max_length: int = 100,
    temperature: float = 0.8,
    batch_size: int = 8
) -> List[str]:
    """
    Translate a list of sentences
    
    Args:
        model: Translation model
        sentences: List of source sentences
        device: Device to run inference on
        max_length: Maximum length of generated translation
        temperature: Sampling temperature
        batch_size: Batch size for inference
        
    Returns:
        List of translated sentences
    """
    model.eval()
    model = model.to(device)
    
    translations = []
    
    for i in range(0, len(sentences), batch_size):
        batch_sentences = sentences[i:i+batch_size]
        
        # Tokenize batch
        encodings = model.source_tokenizer(
            batch_sentences,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors='pt'
        )
        
        # Generate translations (Diffusion 방식 사용)
        with torch.no_grad():
            generated_ids = model.generate_diffusion(
                encodings['input_ids'].to(device),
                encodings['attention_mask'].to(device),
                target_length=max_length,
                num_denoising_steps=8,
                temperature=temperature
            )
        
        # Decode translations
        batch_translations = model.target_tokenizer.batch_decode(
            generated_ids, 
            skip_special_tokens=True
        )
        translations.extend(batch_translations)
    
    return translations


def save_checkpoint(
    model: DualBERTTranslator,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    checkpoint_dir: str
):
    """Save model checkpoint"""
    checkpoint_path = Path(checkpoint_dir) / f"checkpoint_epoch_{epoch}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, checkpoint_path)
    
    print(f"Checkpoint saved to {checkpoint_path}")


def load_checkpoint(
    model: DualBERTTranslator,
    checkpoint_path: str,
    device: str = 'cuda'
) -> DualBERTTranslator:
    """Load model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Model loaded from {checkpoint_path}")
    return model


def main():
    parser = argparse.ArgumentParser(description='Train Dual BERT Translation Model')
    
    # Model arguments
    parser.add_argument('--source_bert', type=str, 
                        default='bert-base-uncased',
                        help='Source language BERT model name')
    parser.add_argument('--target_bert', type=str,
                        default='bert-base-chinese',
                        help='Target language BERT model name')
    parser.add_argument('--n_decoder_blocks', type=int, default=6,
                        help='Number of decoder blocks')
    parser.add_argument('--max_length', type=int, default=512,
                        help='Maximum sequence length')
    
    # Data arguments
    parser.add_argument('--train_data', type=str, required=False,
                        help='Path to training data JSON file')
    parser.add_argument('--val_data', type=str, required=False,
                        help='Path to validation data JSON file')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Training batch size')
    
    # Training arguments
    parser.add_argument('--num_epochs', type=int, default=10,
                        help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'],
                        help='Device to use for training')
    
    # Checkpoint arguments
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--load_checkpoint', type=str, required=False,
                        help='Path to checkpoint to load')
    
    # Inference arguments
    parser.add_argument('--inference_only', action='store_true',
                        help='Run inference only')
    parser.add_argument('--test_sentences', type=str, nargs='+',
                        help='Sentences to translate in inference mode')
    
    # Demo mode
    parser.add_argument('--demo', action='store_true',
                        help='Run in demo mode with sample data')
    
    args = parser.parse_args()
    
    # Set device
    device = args.device if torch.cuda.is_available() else 'cpu'
    if device != args.device:
        print(f"CUDA not available, using CPU instead")
    
    # Initialize model
    print(f"Initializing model...")
    print(f"Source BERT: {args.source_bert}")
    print(f"Target BERT: {args.target_bert}")
    
    model = DualBERTTranslator(
        source_bert_name=args.source_bert,
        target_bert_name=args.target_bert,
        n_decoder_blocks=args.n_decoder_blocks,
        max_length=args.max_length,
        dropout=args.dropout
    )
    
    # Load checkpoint if specified
    if args.load_checkpoint:
        model = load_checkpoint(model, args.load_checkpoint, device)
    
    # Inference mode
    if args.inference_only:
        if not args.test_sentences:
            print("Please provide sentences to translate with --test_sentences")
            return
        
        print("\nTranslating sentences...")
        translations = translate_sentences(
            model, 
            args.test_sentences,
            device=device
        )
        
        for source, target in zip(args.test_sentences, translations):
            print(f"\nSource: {source}")
            print(f"Translation: {target}")
        
        return
    
    # Demo mode
    if args.demo:
        print("\n=== Running in DEMO mode ===")
        
        # Sample data for demo
        source_texts = [
            "Hello, how are you?",
            "I love machine learning.",
            "The weather is nice today.",
            "What is your name?",
            "Thank you very much.",
            "Good morning!",
            "See you tomorrow.",
            "I am learning Chinese."
        ]
        
        # Example target texts (Chinese)
        target_texts = [
            "你好，你好吗？",
            "我喜欢机器学习。",
            "今天天气很好。",
            "你叫什么名字？",
            "非常感谢。",
            "早上好！",
            "明天见。",
            "我在学中文。"
        ]
        
        # Split into train and validation
        train_source = source_texts[:6]
        train_target = target_texts[:6]
        val_source = source_texts[6:]
        val_target = target_texts[6:]
        
    else:
        # Load actual data
        if not args.train_data:
            print("Please provide training data with --train_data or use --demo mode")
            return
        
        print(f"\nLoading training data from {args.train_data}")
        train_source, train_target = load_translation_data(args.train_data)
        
        if args.val_data:
            print(f"Loading validation data from {args.val_data}")
            val_source, val_target = load_translation_data(args.val_data)
        else:
            # Use last 10% as validation
            split_idx = int(len(train_source) * 0.9)
            val_source = train_source[split_idx:]
            val_target = train_target[split_idx:]
            train_source = train_source[:split_idx]
            train_target = train_target[:split_idx]
    
    print(f"\nTraining samples: {len(train_source)}")
    print(f"Validation samples: {len(val_source)}")
    
    # Create datasets
    train_dataset = TranslationDataset(
        train_source, 
        train_target,
        model.source_tokenizer,
        model.target_tokenizer,
        max_length=128
    )
    
    val_dataset = TranslationDataset(
        val_source,
        val_target,
        model.source_tokenizer,
        model.target_tokenizer,
        max_length=128
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False
    )
    
    # Training
    print(f"\n=== Starting Training ===")
    print(f"Epochs: {args.num_epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Device: {device}")
    
    # Train model with validation
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=args.learning_rate, 
        weight_decay=0.01
    )
    criterion = torch.nn.CrossEntropyLoss(
        ignore_index=model.target_tokenizer.pad_token_id
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=args.num_epochs
    )
    
    best_val_loss = float('inf')
    
    for epoch in range(args.num_epochs):
        # Training
        model.train()
        total_train_loss = 0
        
        for batch in train_loader:
            source_ids = batch['source_ids'].to(device)
            source_mask = batch['source_mask'].to(device)
            target_ids = batch['target_ids'].to(device)
            target_mask = batch['target_mask'].to(device)
            
            # Shift target for teacher forcing
            target_input = target_ids[:, :-1]
            target_output = target_ids[:, 1:]
            target_mask_input = target_mask[:, :-1]
            
            # Forward pass
            logits, _ = model(source_ids, source_mask, target_input, target_mask_input)
            
            # Calculate loss
            loss = criterion(
                logits.reshape(-1, logits.size(-1)), 
                target_output.reshape(-1)
            )
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_train_loss += loss.item()
        
        scheduler.step()
        avg_train_loss = total_train_loss / len(train_loader)
        
        # Validation
        val_loss = evaluate_model(model, val_loader, device)
        
        print(f"Epoch {epoch+1}/{args.num_epochs} - "
            f"Train Loss: {avg_train_loss:.4f}, "
            f"Val Loss: {val_loss:.4f}")
        
        # Save checkpoint if best validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                model, optimizer, epoch+1, val_loss, 
                args.checkpoint_dir
            )
        
        # Unfreeze BERT params after few epochs
        if epoch == args.num_epochs // 3:
            print("Unfreezing BERT parameters for fine-tuning...")
            model.unfreeze_bert_params()
            # Update optimizer with different learning rates
            optimizer = torch.optim.AdamW([
                {'params': model.source_bert.parameters(), 'lr': args.learning_rate * 0.1},
                {'params': model.target_bert.parameters(), 'lr': args.learning_rate * 0.1},
                {'params': model.decoder_blocks.parameters(), 'lr': args.learning_rate},
                {'params': model.output_projection.parameters(), 'lr': args.learning_rate}
            ])
    
    print(f"\n=== Training Complete ===")
    print(f"Best validation loss: {best_val_loss:.4f}")
    
    # Test translation on a few examples
    print("\n=== Sample Translations ===")
    test_sentences = val_source[:3] if val_source else ["Hello world!", "How are you?"]
    translations = translate_sentences(model, test_sentences, device)
    
    for source, target, pred in zip(test_sentences, val_target[:3] if val_target else [""] * len(test_sentences), translations):
        print(f"\nSource: {source}")
        if target:
            print(f"Target: {target}")
        print(f"Predicted: {pred}")


if __name__ == "__main__":
    main()