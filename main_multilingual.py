"""
다국어 번역 모델 학습을 위한 메인 스크립트
Target model: kakaobank/kf-deberta-base (고정)
Source models: 언어별 자동 switching (영어/중국어/일본어)
"""

import torch
from torch.utils.data import DataLoader
import argparse
import json
from pathlib import Path
from typing import List, Dict, Any
from datasets import load_dataset
import numpy as np

# Import from translate_trainer.py
from translate_trainer import (
    MultiBERTTranslator,
    MultilingualTranslationDataset,
    train_multilingual_model
)


def load_multilingual_dataset(dataset_name: str = "liboaccn/nmt-parallel-corpus", 
                            target_languages: List[str] = ["ko"],
                            source_languages: List[str] = ["en", "zh", "ja"],
                            max_samples_per_lang: int = 50000,
                            split: str = "train") -> List[Dict[str, Any]]:
    """
    다국어 병렬 코퍼스 로드 및 전처리
    
    Args:
        dataset_name: HuggingFace 데이터셋 이름
        target_languages: 타겟 언어 목록 (한국어 고정)
        source_languages: 소스 언어 목록 
        max_samples_per_lang: 언어별 최대 샘플 수
        split: 데이터 분할 ('train', 'validation', 'test')
    
    Returns:
        필터링된 데이터 샘플 리스트
    """
    print(f"로딩 중: {dataset_name} 데이터셋...")
    
    # HuggingFace 데이터셋 로드
    dataset = load_dataset(dataset_name, split=split)
    
    print(f"전체 데이터 크기: {len(dataset)}")
    print(f"데이터 구조: {dataset.features}")
    
    # 타겟 언어와 소스 언어 조합으로 필터링
    filtered_samples = []
    lang_counts = {}
    
    for sample in dataset:
        src_lang = sample['src_lang']
        tgt_lang = sample['tgt_lang']
        src_txt = sample['src_txt']
        tgt_txt = sample['tgt_txt']
        
        # 우리 모델은 영어/중국어/일본어 → 한국어
        # 케이스 1: 이미 올바른 방향 (소스→한국어)
        if tgt_lang in target_languages and src_lang in source_languages:
            final_src_lang = src_lang
            final_src_txt = src_txt
            final_tgt_txt = tgt_txt
            
        # 케이스 2: 반전 필요 (한국어→소스언어, 예: ko-zh)
        elif src_lang in target_languages and tgt_lang in source_languages:
            # source와 target을 바꿔서 사용
            final_src_lang = tgt_lang  # zh가 소스가 됨
            final_src_txt = tgt_txt    # 중국어 텍스트가 소스가 됨
            final_tgt_txt = src_txt    # 한국어 텍스트가 타겟이 됨
            print(f"언어 쌍 반전: {src_lang}-{tgt_lang} → {final_src_lang}-ko")
            
        else:
            continue  # 지원하지 않는 언어 쌍
        
        # 언어별 샘플 수 제한
        if final_src_lang not in lang_counts:
            lang_counts[final_src_lang] = 0
        
        if lang_counts[final_src_lang] < max_samples_per_lang:
            filtered_samples.append({
                'src_txt': final_src_txt,
                'tgt_txt': final_tgt_txt,
                'src_lang': final_src_lang,
                'tgt_lang': 'ko',  # 항상 한국어가 타겟
                'dataset': sample.get('dataset', 'unknown')
            })
            lang_counts[final_src_lang] += 1
    
    print(f"\n언어별 데이터 분포:")
    for lang, count in lang_counts.items():
        print(f"  {lang}: {count:,} 샘플")
    
    print(f"총 필터링된 샘플: {len(filtered_samples):,}")
    
    return filtered_samples


def create_balanced_dataset(samples: List[Dict[str, Any]], 
                          samples_per_lang: int = 10000) -> List[Dict[str, Any]]:
    """
    언어별로 균형잡힌 데이터셋 생성
    
    Args:
        samples: 전체 샘플 리스트
        samples_per_lang: 언어별 샘플 수
    
    Returns:
        균형잡힌 샘플 리스트
    """
    lang_samples = {}
    
    # 언어별로 샘플 분류
    for sample in samples:
        lang = sample['src_lang']
        if lang not in lang_samples:
            lang_samples[lang] = []
        lang_samples[lang].append(sample)
    
    # 각 언어에서 지정된 수만큼 샘플링
    balanced_samples = []
    for lang, lang_sample_list in lang_samples.items():
        np.random.shuffle(lang_sample_list)
        selected = lang_sample_list[:samples_per_lang]
        balanced_samples.extend(selected)
        print(f"{lang}: {len(selected)} 샘플 선택")
    
    # 전체 데이터 셔플
    np.random.shuffle(balanced_samples)
    
    return balanced_samples


def evaluate_multilingual_model(
    model: MultiBERTTranslator,
    eval_loader: DataLoader,
    device: str = 'cuda'
) -> Dict[str, float]:
    """
    다국어 모델 평가
    
    Args:
        model: 번역 모델
        eval_loader: 검증 데이터 로더
        device: 디바이스
        
    Returns:
        언어별 평가 결과
    """
    model.eval()
    model = model.to(device)
    
    criterion = torch.nn.CrossEntropyLoss(
        ignore_index=model.target_tokenizer.pad_token_id
    )
    
    lang_losses = {}
    lang_counts = {}
    
    with torch.no_grad():
        for batch in eval_loader:
            source_ids = batch['source_ids'].to(device)
            source_mask = batch['source_mask'].to(device)
            target_ids = batch['target_ids'].to(device)
            target_mask = batch['target_mask'].to(device)
            source_langs = batch['source_lang']
            
            # 언어별로 처리
            for i, lang in enumerate(source_langs):
                sample_source_ids = source_ids[i:i+1]
                sample_source_mask = source_mask[i:i+1]
                sample_target_ids = target_ids[i:i+1]
                sample_target_mask = target_mask[i:i+1]
                
                # Shift target for evaluation
                target_input = sample_target_ids[:, :-1]
                target_output = sample_target_ids[:, 1:]
                target_mask_input = sample_target_mask[:, :-1]
                
                # Forward pass
                logits, _ = model(sample_source_ids, sample_source_mask, 
                                target_input, target_mask_input, lang)
                
                # Calculate loss
                loss = criterion(
                    logits.reshape(-1, logits.size(-1)), 
                    target_output.reshape(-1)
                )
                
                # 언어별 통계 누적
                if lang not in lang_losses:
                    lang_losses[lang] = 0
                    lang_counts[lang] = 0
                
                lang_losses[lang] += loss.item()
                lang_counts[lang] += 1
    
    # 언어별 평균 계산
    results = {}
    total_loss = 0
    total_count = 0
    
    for lang in lang_losses:
        avg_loss = lang_losses[lang] / lang_counts[lang]
        results[lang] = avg_loss
        total_loss += lang_losses[lang]
        total_count += lang_counts[lang]
    
    results['overall'] = total_loss / total_count
    
    return results


def translate_multilingual_sentences(
    model: MultiBERTTranslator,
    test_data: List[Dict[str, Any]],
    device: str = 'cuda',
    max_length: int = 100,
    temperature: float = 0.8
) -> List[Dict[str, str]]:
    """
    다국어 문장 번역
    
    Args:
        model: 번역 모델
        test_data: 테스트 데이터 (src_txt, src_lang 포함)
        device: 디바이스
        max_length: 최대 생성 길이
        temperature: 샘플링 온도
        
    Returns:
        번역 결과 리스트
    """
    model.eval()
    model = model.to(device)
    
    results = []
    
    for sample in test_data:
        src_text = sample['src_txt']
        src_lang = sample['src_lang']
        tgt_text = sample.get('tgt_txt', '')
        
        # 언어별 토크나이저 선택
        tokenizer = model.source_tokenizers[src_lang]
        
        # 토크나이징
        encoding = tokenizer(
            src_text,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors='pt'
        )
        
        # 번역 생성 (Diffusion 방식 사용)
        with torch.no_grad():
            generated_ids = model.generate_diffusion(
                encoding['input_ids'].to(device),
                encoding['attention_mask'].to(device),
                src_lang,
                target_length=max_length,
                num_denoising_steps=8,
                temperature=temperature
            )
        
        # 디코딩
        translation = model.target_tokenizer.decode(
            generated_ids[0], 
            skip_special_tokens=True
        )
        
        results.append({
            'source': src_text,
            'source_lang': src_lang,
            'target': tgt_text,
            'prediction': translation
        })
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Train Multilingual Translation Model')
    
    # Model arguments
    parser.add_argument('--target_bert', type=str, 
                        default='kakaobank/kf-deberta-base',
                        help='Target language BERT model name (fixed)')
    parser.add_argument('--source_models', type=str, nargs='+',
                        default=['microsoft/deberta-v3-base', 'nghuyong/ernie-3.0-medium-zh', 'ku-nlp/deberta-v3-base-japanese'],
                        help='Source language BERT model names')
    parser.add_argument('--source_langs', type=str, nargs='+',
                        default=['en', 'zh', 'ja'],
                        help='Source language codes')
    parser.add_argument('--n_decoder_blocks', type=int, default=6,
                        help='Number of decoder blocks')
    parser.add_argument('--max_length', type=int, default=512,
                        help='Maximum sequence length')
    
    # Data arguments
    parser.add_argument('--dataset_name', type=str, 
                        default='liboaccn/nmt-parallel-corpus',
                        help='HuggingFace dataset name')
    parser.add_argument('--max_samples_per_lang', type=int, default=50000,
                        help='Maximum samples per language')
    parser.add_argument('--samples_per_lang', type=int, default=10000,
                        help='Balanced samples per language')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Training batch size')
    parser.add_argument('--val_split', type=float, default=0.1,
                        help='Validation split ratio')
    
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
    parser.add_argument('--checkpoint_dir', type=str, default='./multilingual_checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--load_checkpoint', type=str, required=False,
                        help='Path to checkpoint to load')
    
    # Inference arguments
    parser.add_argument('--inference_only', action='store_true',
                        help='Run inference only')
    parser.add_argument('--test_samples', type=int, default=10,
                        help='Number of test samples for inference')
    
    # Demo mode
    parser.add_argument('--demo', action='store_true',
                        help='Run in demo mode with sample data')
    
    args = parser.parse_args()
    
    # Set device
    device = args.device if torch.cuda.is_available() else 'cpu'
    if device != args.device:
        print(f"CUDA를 사용할 수 없어 CPU를 사용합니다")
    
    # Source model mapping 생성
    source_bert_models = {}
    for lang, model_name in zip(args.source_langs, args.source_models):
        source_bert_models[lang] = model_name
    
    print(f"Source model mapping:")
    for lang, model in source_bert_models.items():
        print(f"  {lang}: {model}")
    print(f"Target model: {args.target_bert}")
    
    # Initialize model
    print(f"\n모델 초기화 중...")
    model = MultiBERTTranslator(
        target_bert_name=args.target_bert,
        source_bert_models=source_bert_models,
        n_decoder_blocks=args.n_decoder_blocks,
        max_length=args.max_length,
        dropout=args.dropout
    )
    
    # Load checkpoint if specified
    if args.load_checkpoint:
        print(f"체크포인트 로드 중: {args.load_checkpoint}")
        checkpoint = torch.load(args.load_checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print("모델 로드 완료")
    
    # Demo mode
    if args.demo:
        print("\n=== 데모 모드 실행 ===")
        
        # Sample data for demo
        demo_samples = [
            {'src_txt': "Hello, how are you?", 'src_lang': 'en', 'tgt_txt': "안녕하세요, 어떻게 지내세요?"},
            {'src_txt': "I love machine learning.", 'src_lang': 'en', 'tgt_txt': "저는 기계학습을 좋아합니다."},
            {'src_txt': "你好，很高兴见到你。", 'src_lang': 'zh', 'tgt_txt': "안녕하세요, 만나서 반갑습니다."},
            {'src_txt': "今天天气很好。", 'src_lang': 'zh', 'tgt_txt': "오늘 날씨가 좋네요."},
            {'src_txt': "こんにちは、元気ですか？", 'src_lang': 'ja', 'tgt_txt': "안녕하세요, 잘 지내시나요?"},
            {'src_txt': "私は日本人です。", 'src_lang': 'ja', 'tgt_txt': "저는 일본사람입니다."},
        ]
        
        # 데이터 분할
        val_size = 2
        train_samples = demo_samples[:-val_size]
        val_samples = demo_samples[-val_size:]
        
    else:
        # 실제 데이터 로드
        print(f"\n데이터 로드 중...")
        all_samples = load_multilingual_dataset(
            dataset_name=args.dataset_name,
            target_languages=["ko"],
            source_languages=args.source_langs,
            max_samples_per_lang=args.max_samples_per_lang
        )
        
        # 균형잡힌 데이터셋 생성
        balanced_samples = create_balanced_dataset(all_samples, args.samples_per_lang)
        
        # Train/validation 분할
        val_size = int(len(balanced_samples) * args.val_split)
        train_samples = balanced_samples[:-val_size]
        val_samples = balanced_samples[-val_size:]
    
    print(f"\n학습 샘플: {len(train_samples)}")
    print(f"검증 샘플: {len(val_samples)}")
    
    # Inference mode
    if args.inference_only:
        print("\n=== 추론 모드 ===")
        test_samples = val_samples[:args.test_samples]
        
        translations = translate_multilingual_sentences(
            model, test_samples, device
        )
        
        for result in translations:
            print(f"\n[{result['source_lang']}] Source: {result['source']}")
            if result['target']:
                print(f"Target: {result['target']}")
            print(f"Prediction: {result['prediction']}")
        
        return
    
    # Create datasets
    train_dataset = MultilingualTranslationDataset(
        train_samples,
        model.source_tokenizers,
        model.target_tokenizer,
        max_length=128
    )
    
    val_dataset = MultilingualTranslationDataset(
        val_samples,
        model.source_tokenizers,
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
    print(f"\n=== 학습 시작 ===")
    print(f"에포크: {args.num_epochs}")
    print(f"배치 크기: {args.batch_size}")
    print(f"학습률: {args.learning_rate}")
    print(f"디바이스: {device}")
    
    # Train model
    train_multilingual_model(
        model=model,
        train_loader=train_loader,
        num_epochs=args.num_epochs,
        lr=args.learning_rate,
        device=device
    )
    
    # Final evaluation
    print(f"\n=== 최종 평가 ===")
    eval_results = evaluate_multilingual_model(model, val_loader, device)
    
    print("언어별 검증 Loss:")
    for lang, loss in eval_results.items():
        print(f"  {lang}: {loss:.4f}")
    
    # Save final model
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    final_path = checkpoint_dir / "final_multilingual_model.pt"
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'source_bert_models': source_bert_models,
        'target_bert_name': args.target_bert,
        'eval_results': eval_results,
    }, final_path)
    
    print(f"\n최종 모델 저장: {final_path}")
    
    # Test translation on a few examples
    print(f"\n=== 번역 예시 ===")
    test_samples = val_samples[:5]
    translations = translate_multilingual_sentences(model, test_samples, device)
    
    for result in translations:
        print(f"\n[{result['source_lang']}] 원문: {result['source']}")
        if result['target']:
            print(f"정답: {result['target']}")
        print(f"번역: {result['prediction']}")


if __name__ == "__main__":
    main()