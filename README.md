# Diffusion 기반 Cross-Attention 다국어 번역 모델

Stable Diffusion에서 영감을 받은 diffusion process를 텍스트 번역에 적용한 모델입니다. Target model은 `kakaobank/kf-deberta-base`로 고정하고, source 언어에 따라 적절한 BERT 모델을 자동으로 선택합니다.

## 📊 데이터셋
- **메인 데이터셋**: `liboaccn/nmt-parallel-corpus`
- **지원 언어 방향**: 영어/중국어/일본어 → 한국어
- **데이터 처리**: `ko-zh` 같은 역방향 데이터는 자동으로 source-target 반전하여 활용

## 🤖 모델 구성 (hdim=768)

### Target Model (고정)
- **한국어**: `kakaobank/kf-deberta-base`

### Source Models (언어별 자동 switching)
- **영어**: `microsoft/deberta-v3-base`
- **중국어**: `nghuyong/ernie-3.0-medium-zh`  
- **일본어**: `ku-nlp/deberta-v3-base-japanese`

## 🏗️ 아키텍처 특징

### Diffusion Process
- **Noise Initialization**: 랜덤 토큰으로 시작
- **Iterative Denoising**: 여러 스텝에 걸친 점진적 개선
- **Timestep Embedding**: 각 denoising 스텝의 noise level 정보
- **Progressive Refinement**: 초기 탐색 → 점진적 확정

### Cross-Attention Conditioning
- Source 언어 정보를 조건으로 활용 (Stable Diffusion의 text conditioning과 유사)
- U-Net style decoder blocks
- 언어별 차원 매핑을 위한 projection layers

## 📁 파일 구조

```
translator/
├── translate_trainer.py       # 모델 클래스 및 학습 함수
├── main_multilingual.py      # 다국어 모델 메인 스크립트  
├── main-py-translation.py    # 기존 단일 언어 모델 스크립트
├── run_diffusion_demo.py     # Diffusion 데모 실행 스크립트
├── data_parse.ipynb          # 데이터 분석 노트북
└── README.md                 # 이 파일
```

## 🚀 사용법

### 1. 다국어 Diffusion 모델 (추천)

#### 빠른 데모 실행
```bash
# Diffusion 방식 데모
python run_diffusion_demo.py

# 추론 전용 데모
python run_diffusion_demo.py inference

# Diffusion process 설명
python run_diffusion_demo.py explain
```

#### 직접 실행
```bash
# 데모 모드 (샘플 데이터로 빠른 테스트)
python main_multilingual.py --demo --num_epochs 3 --batch_size 2

# 실제 데이터로 학습
python main_multilingual.py \
    --dataset_name liboaccn/nmt-parallel-corpus \
    --samples_per_lang 10000 \
    --num_epochs 10 \
    --batch_size 16 \
    --learning_rate 1e-4

# 추론 모드
python main_multilingual.py \
    --inference_only \
    --load_checkpoint multilingual_checkpoints/final_multilingual_model.pt \
    --test_samples 5
```

### 2. 기존 단일 언어 모델 (하위 호환성)

```bash
# Demo 모드
python main-py-translation.py --demo --num_epochs 5

# 실제 데이터로 학습
python main-py-translation.py --train_data train.json --val_data val.json \
    --source_bert microsoft/deberta-v3-base \
    --target_bert kakaobank/kf-deberta-base \
    --num_epochs 20 --batch_size 32

# 체크포인트에서 재개
python main-py-translation.py --load_checkpoint checkpoints/checkpoint_epoch_10.pt \
    --train_data train.json

# 추론 모드
python main-py-translation.py --inference_only --load_checkpoint best_model.pt \
    --test_sentences "Hello world" "How are you?"
```

## 🔄 Diffusion Process 설명

### 1️⃣ Noise Initialization
```python
# 랜덤 토큰으로 타겟 시퀀스 초기화
generated = torch.randint(0, vocab_size, (batch_size, target_length))
generated[:, 0] = [CLS]  # 시작 토큰 고정
generated[:, -1] = [SEP]  # 끝 토큰 고정
```

### 2️⃣ Iterative Denoising
```python
for step in range(num_denoising_steps):
    noise_level = (num_denoising_steps - step - 1) / num_denoising_steps
    
    # Timestep embedding 추가
    target_features = target_embeddings + noise_embedding
    
    # Cross-attention으로 source 조건 적용
    for decoder_block in self.decoder_blocks:
        target_features, _ = decoder_block(
            target_features,    # 현재 상태
            source_features,    # 조건 (source 언어)
            ...
        )
    
    # Denoised tokens 예측
    predicted_tokens = model_prediction(target_features)
    generated = update_tokens(generated, predicted_tokens)
```

### 3️⃣ Progressive Refinement
- **초기 스텝**: 높은 temperature로 탐색적 샘플링
- **중간 스텝**: 점진적으로 temperature 감소
- **최종 스텝**: Greedy selection으로 확정

## 📊 주요 기능

### MultiBERTTranslator 클래스
- 언어별 source model 자동 switching
- 동적 토크나이저 선택  
- Diffusion-style generation
- 언어별 projection layer를 통한 차원 맞춤

### MultilingualTranslationDataset 클래스
- HuggingFace 데이터셋 자동 로딩
- 언어별 균형잡힌 샘플링
- 지원하지 않는 언어 자동 필터링

### train_multilingual_model 함수
- 언어별 학습 통계 제공
- 동적 source model selection
- 언어별 다른 학습률 적용

## 📋 데이터 구조

입력 데이터는 다음 형식을 따릅니다:
```python
{
    'src_txt': 'Hello, how are you?',
    'tgt_txt': '안녕하세요, 어떻게 지내세요?', 
    'src_lang': 'en',
    'tgt_lang': 'ko',
    'dataset': 'source_dataset_name'
}
```

## 🛠️ 요구사항

```bash
pip install torch transformers datasets numpy
```

## 📈 성능 모니터링

학습 중 언어별 통계가 실시간으로 출력됩니다:
```
Epoch 1/10, Overall Loss: 3.2145
  en: Loss 3.1234 (Samples: 1250)
  zh: Loss 3.3456 (Samples: 1250) 
  ja: Loss 3.1789 (Samples: 1250)
```

## 🎯 모델 특장점

1. **Diffusion Process**: Stable Diffusion의 denoising 방식을 텍스트에 적용
2. **Non-autoregressive**: 전체 시퀀스를 동시에 처리하여 속도 향상
3. **Cross-attention Conditioning**: Source 정보를 효과적으로 활용
4. **언어별 Adaptation**: 각 언어에 특화된 BERT 모델 사용
5. **점진적 개선**: 여러 denoising 스텝을 통한 품질 향상