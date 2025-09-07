import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from torch.utils.data import DataLoader, Dataset
import math


class CrossAttentionLayer(nn.Module):
    """이미지 생성 모델의 Cross-Attention을 번역에 적용"""
    def __init__(self, d_model, n_heads=8, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = d_model
        self.d_k = d_model // n_heads
        
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, query, key_value, mask=None):
        """
        query: target language features (from target BERT)
        key_value: source language features (from source BERT)
        """
        batch_size = query.size(0)
        
        # Residual connection을 위해 원본 query 저장
        residual = query
        
        # Q, K, V 계산
        Q = self.q_linear(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.k_linear(key_value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.v_linear(key_value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Mask 적용 (source padding mask)
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(1)
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Softmax
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Attention 적용
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # Output projection
        output = self.out_linear(context)
        output = self.dropout(output)
        
        # Residual connection & layer norm
        output = self.layer_norm(output + residual)
        
        return output, attn_weights


class TranslationDecoderBlock(nn.Module):
    """Stable Diffusion의 U-Net 블록처럼 Self-Attention과 Cross-Attention을 결합"""
    def __init__(self, d_model, n_heads=8, dropout=0.1, ff_dim=2048):
        super().__init__()
        
        # Self-attention (target language 내부)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        
        # Cross-attention (source → target)
        self.cross_attn = CrossAttentionLayer(d_model, n_heads, dropout)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            #nn.Linear(d_model, ff_dim),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            #nn.Linear(ff_dim, d_model),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout)
        )
        self.norm3 = nn.LayerNorm(d_model)
        
    def forward(self, target_features, source_features, target_mask=None, source_mask=None):
        # Self-attention on target
        residual = target_features
        target_features = self.norm1(target_features)
        attn_output, _ = self.self_attn(target_features, target_features, target_features, 
                                        key_padding_mask=target_mask)
        target_features = residual + attn_output
        
        # Cross-attention (source conditioning)
        target_features, cross_attn_weights = self.cross_attn(target_features, source_features, source_mask)
        
        # Feed-forward
        residual = target_features
        target_features = self.norm3(target_features)
        target_features = residual + self.ffn(target_features)
        
        return target_features, cross_attn_weights


class MultiBERTTranslator(nn.Module):
    """다중 언어 소스 모델과 고정된 타겟 모델을 사용한 번역 모델"""
    def __init__(self, 
                target_bert_name='kakaobank/kf-deberta-base',
                source_bert_models=None,
                n_decoder_blocks=6,
                max_length=512,
                dropout=0.06):
        super().__init__()
        
        # 기본 소스 모델 설정 (언어별)
        if source_bert_models is None:
            source_bert_models = {
                'en': 'bert-base-uncased',           # 영어
                'zh': 'bert-base-chinese',           # 중국어  
                'ja': 'cl-tohoku/bert-base-japanese-whole-word-masking'  # 일본어
            }
        
        self.source_bert_models = source_bert_models
        
        # Source language encoders를 딕셔너리로 저장
        self.source_berts = nn.ModuleDict()
        self.source_tokenizers = {}
        
        for lang, model_name in source_bert_models.items():
            self.source_berts[lang] = AutoModel.from_pretrained(model_name)
            self.source_tokenizers[lang] = AutoTokenizer.from_pretrained(model_name)
        
        # Target language encoder/decoder (고정)
        self.target_bert = AutoModel.from_pretrained(target_bert_name)
        self.target_tokenizer = AutoTokenizer.from_pretrained(target_bert_name)
        
        # Target dimension (모든 source를 이 차원으로 맞춤)
        self.target_dim = self.target_bert.config.hidden_size
        
        # Source projection layers (언어별 차원 맞추기)
        self.source_projections = nn.ModuleDict()
        for lang, model_name in source_bert_models.items():
            # 각 소스 모델의 hidden size 가져오기
            temp_model = AutoModel.from_pretrained(model_name)
            source_dim = temp_model.config.hidden_size
            
            if source_dim != self.target_dim:
                self.source_projections[lang] = nn.Linear(source_dim, self.target_dim)
            else:
                self.source_projections[lang] = nn.Identity()
            
            del temp_model  # 메모리 절약
            
        # Decoder blocks (like U-Net blocks in Stable Diffusion)
        self.decoder_blocks = nn.ModuleList([
            TranslationDecoderBlock(self.target_dim, n_heads=8, dropout=dropout)
            for _ in range(n_decoder_blocks)
        ])
        
        # Output projection to target vocabulary
        self.output_projection = nn.Linear(self.target_dim, self.target_bert.config.vocab_size)
        
        # Positional encoding for decoder
        self.max_length = max_length
        self.pos_encoding = self._create_positional_encoding(max_length, self.target_dim)
        
        # Freeze BERT parameters initially (optional)
        self.freeze_bert_params()
        
    def _create_positional_encoding(self, max_len, d_model):
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return nn.Parameter(pe.unsqueeze(0), requires_grad=False)
    
    def freeze_bert_params(self):
        """초기 학습 시 BERT 파라미터를 고정 (선택적)"""
        for lang in self.source_berts:
            for param in self.source_berts[lang].parameters():
                param.requires_grad = False
        for param in self.target_bert.parameters():
            param.requires_grad = False
    
    def unfreeze_bert_params(self):
        """Fine-tuning 시 BERT 파라미터 해제"""
        for lang in self.source_berts:
            for param in self.source_berts[lang].parameters():
                param.requires_grad = True
        for param in self.target_bert.parameters():
            param.requires_grad = True
    
    def encode_source(self, source_ids, source_mask, source_lang):
        """Source language encoding with language-specific model"""
        if source_lang not in self.source_berts:
            raise ValueError(f"Unsupported source language: {source_lang}")
        
        source_bert = self.source_berts[source_lang]
        source_projection = self.source_projections[source_lang]
        
        source_outputs = source_bert(
            input_ids=source_ids,
            attention_mask=source_mask
        )
        source_features = source_outputs.last_hidden_state
        
        # Project to target dimension if needed
        source_features = source_projection(source_features)
        
        return source_features
    
    def forward(self, source_ids, source_mask, target_ids, target_mask, source_lang):
        """
        source_ids: source language token ids
        source_mask: source attention mask
        target_ids: target language token ids (for teacher forcing)
        target_mask: target attention mask
        source_lang: source language code (e.g., 'en', 'zh', 'ja')
        """
        batch_size, target_len = target_ids.shape
        
        # 1. Encode source text with language-specific model
        source_features = self.encode_source(source_ids, source_mask, source_lang)
        
        # 2. Get target embeddings
        target_embeddings = self.target_bert.embeddings(target_ids)
        
        # Add positional encoding
        target_features = target_embeddings + self.pos_encoding[:, :target_len, :]
        
        # 3. Pass through decoder blocks with cross-attention
        # (like U-Net blocks with text conditioning)
        all_cross_attentions = []
        
        for decoder_block in self.decoder_blocks:
            target_features, cross_attn = decoder_block(
                target_features, 
                source_features,
                ~target_mask if target_mask is not None else None,
                ~source_mask if source_mask is not None else None
            )
            all_cross_attentions.append(cross_attn)
        
        # 4. Project to vocabulary
        logits = self.output_projection(target_features)
        
        return logits, all_cross_attentions
    
    def generate_diffusion(self, source_ids, source_mask, source_lang, target_length=None, 
                          num_denoising_steps=10, temperature=1.0):
        """
        Diffusion-style 번역 생성 (Stable Diffusion과 유사한 denoising process)
        
        Args:
            source_ids: 소스 언어 토큰 IDs
            source_mask: 소스 attention mask  
            source_lang: 소스 언어 코드
            target_length: 타겟 시퀀스 길이
            num_denoising_steps: Denoising 스텝 수
            temperature: 샘플링 온도
        """
        self.eval()
        device = source_ids.device
        batch_size = source_ids.size(0)
        
        # 타겟 길이 결정
        if target_length is None:
            source_length = source_mask.sum(dim=1).max().item()
            target_length = min(int(source_length * 1.2), 128)
        
        with torch.no_grad():
            # Encode source (like text conditioning in Stable Diffusion)
            source_features = self.encode_source(source_ids, source_mask, source_lang)
            
            # Initialize with noise (random tokens)
            vocab_size = self.target_tokenizer.vocab_size
            generated = torch.randint(0, vocab_size, (batch_size, target_length), 
                                    dtype=torch.long, device=device)
            
            # Set [CLS] and [SEP] tokens (fixed anchors)
            generated[:, 0] = self.target_tokenizer.cls_token_id
            generated[:, -1] = self.target_tokenizer.sep_token_id
            
            # Create attention mask
            target_mask = torch.ones((batch_size, target_length), dtype=torch.bool, device=device)
            
            # Diffusion denoising process (like U-Net denoising in Stable Diffusion)
            for step in range(num_denoising_steps):
                # Current denoising step (0 = most noisy, num_denoising_steps-1 = least noisy)
                noise_level = (num_denoising_steps - step - 1) / num_denoising_steps
                
                # Get target embeddings for current state
                target_embeddings = self.target_bert.embeddings(generated)
                target_features = target_embeddings + self.pos_encoding[:, :target_length, :]
                
                # Add noise level encoding (similar to timestep embedding in diffusion)
                noise_embedding = torch.full((batch_size, target_length, 1), 
                                           noise_level, device=device)
                target_features = torch.cat([target_features, noise_embedding], dim=-1)
                
                # Project back to original dimension
                if not hasattr(self, 'noise_proj'):
                    self.noise_proj = nn.Linear(self.target_dim + 1, self.target_dim).to(device)
                target_features = self.noise_proj(target_features)
                
                # Pass through decoder blocks (like U-Net blocks with cross-attention)
                for decoder_block in self.decoder_blocks:
                    target_features, _ = decoder_block(
                        target_features,
                        source_features,
                        ~target_mask,
                        ~source_mask if source_mask is not None else None
                    )
                
                # Predict denoised tokens
                logits = self.output_projection(target_features)
                
                # Temperature scaling based on denoising step
                step_temperature = temperature * (noise_level + 0.1)  # Higher temp for early steps
                scaled_logits = logits / step_temperature
                
                # Sample or select tokens
                if step < num_denoising_steps - 1:
                    # Stochastic sampling for intermediate steps
                    probs = F.softmax(scaled_logits, dim=-1)
                    predicted_tokens = torch.multinomial(
                        probs.view(-1, probs.size(-1)), 1
                    ).view(batch_size, target_length)
                else:
                    # Greedy selection for final step
                    predicted_tokens = torch.argmax(scaled_logits, dim=-1)
                
                # Update tokens (preserve [CLS] and [SEP])
                mask_update = torch.ones_like(generated, dtype=torch.bool)
                mask_update[:, 0] = False  # Don't update [CLS]
                mask_update[:, -1] = False  # Don't update [SEP]
                
                generated = torch.where(mask_update, predicted_tokens, generated)
        
        return generated


# 기존 DualBERTTranslator 클래스 (하위 호환성 유지)
class DualBERTTranslator(nn.Module):
    """두 개의 다른 BERT를 사용한 번역 모델 (이미지 생성 모델 구조 차용)"""
    def __init__(self, 
                source_bert_name='nghuyong/ernie-3.0-medium-zh',
                target_bert_name='kakaobank/kf-deberta-base',
                n_decoder_blocks=6,
                max_length=512,
                dropout=0.06):
        super().__init__()
        
        # Source language encoder (like CLIP text encoder in Stable Diffusion)
        self.source_bert = AutoModel.from_pretrained(source_bert_name)
        self.source_tokenizer = AutoTokenizer.from_pretrained(source_bert_name)
        
        # Target language encoder/decoder
        self.target_bert = AutoModel.from_pretrained(target_bert_name)
        self.target_tokenizer = AutoTokenizer.from_pretrained(target_bert_name)
        
        # Hidden dimensions
        self.source_dim = self.source_bert.config.hidden_size
        self.target_dim = self.target_bert.config.hidden_size
        
        # Projection layers (vocab 크기가 다를 경우 차원 맞추기)
        if self.source_dim != self.target_dim:
            self.source_projection = nn.Linear(self.source_dim, self.target_dim)
        else:
            self.source_projection = nn.Identity()
            
        # Decoder blocks (like U-Net blocks in Stable Diffusion)
        self.decoder_blocks = nn.ModuleList([
            TranslationDecoderBlock(self.target_dim, n_heads=8, dropout=dropout)
            for _ in range(n_decoder_blocks)
        ])
        
        # Output projection to target vocabulary
        self.output_projection = nn.Linear(self.target_dim, self.target_bert.config.vocab_size)
        
        # Positional encoding for decoder
        self.max_length = max_length
        self.pos_encoding = self._create_positional_encoding(max_length, self.target_dim)
        
        # Freeze BERT parameters initially (optional)
        self.freeze_bert_params()
        
    def _create_positional_encoding(self, max_len, d_model):
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return nn.Parameter(pe.unsqueeze(0), requires_grad=False)
    
    def freeze_bert_params(self):
        """초기 학습 시 BERT 파라미터를 고정 (선택적)"""
        for param in self.source_bert.parameters():
            param.requires_grad = False
        for param in self.target_bert.parameters():
            param.requires_grad = False
    
    def unfreeze_bert_params(self):
        """Fine-tuning 시 BERT 파라미터 해제"""
        for param in self.source_bert.parameters():
            param.requires_grad = True
        for param in self.target_bert.parameters():
            param.requires_grad = True
    
    def encode_source(self, source_ids, source_mask):
        """Source language encoding (like CLIP encoding in image generation)"""
        source_outputs = self.source_bert(
            input_ids=source_ids,
            attention_mask=source_mask
        )
        source_features = source_outputs.last_hidden_state
        
        # Project to target dimension if needed
        source_features = self.source_projection(source_features)
        
        return source_features
    
    def forward(self, source_ids, source_mask, target_ids, target_mask):
        """
        source_ids: source language token ids
        source_mask: source attention mask
        target_ids: target language token ids (for teacher forcing)
        target_mask: target attention mask
        """
        batch_size, target_len = target_ids.shape
        
        # 1. Encode source text (like encoding text prompt in Stable Diffusion)
        source_features = self.encode_source(source_ids, source_mask)
        
        # 2. Get target embeddings
        target_embeddings = self.target_bert.embeddings(target_ids)
        
        # Add positional encoding
        target_features = target_embeddings + self.pos_encoding[:, :target_len, :]
        
        # 3. Pass through decoder blocks with cross-attention
        # (like U-Net blocks with text conditioning)
        all_cross_attentions = []
        
        for decoder_block in self.decoder_blocks:
            target_features, cross_attn = decoder_block(
                target_features, 
                source_features,
                ~target_mask if target_mask is not None else None,
                ~source_mask if source_mask is not None else None
            )
            all_cross_attentions.append(cross_attn)
        
        # 4. Project to vocabulary
        logits = self.output_projection(target_features)
        
        return logits, all_cross_attentions
    
    def generate_diffusion(self, source_ids, source_mask, target_length=None, 
                          num_denoising_steps=10, temperature=1.0):
        """Diffusion-style 번역 생성"""
        self.eval()
        device = source_ids.device
        batch_size = source_ids.size(0)
        
        # 타겟 길이 결정
        if target_length is None:
            source_length = source_mask.sum(dim=1).max().item()
            target_length = min(int(source_length * 1.2), 128)
        
        with torch.no_grad():
            # Encode source
            source_features = self.encode_source(source_ids, source_mask)
            
            # Initialize with noise
            vocab_size = self.target_tokenizer.vocab_size
            generated = torch.randint(0, vocab_size, (batch_size, target_length), 
                                    dtype=torch.long, device=device)
            
            # Set fixed tokens
            generated[:, 0] = self.target_tokenizer.cls_token_id
            generated[:, -1] = self.target_tokenizer.sep_token_id
            
            # Create attention mask
            target_mask = torch.ones((batch_size, target_length), dtype=torch.bool, device=device)
            
            # Denoising process
            for step in range(num_denoising_steps):
                noise_level = (num_denoising_steps - step - 1) / num_denoising_steps
                
                # Get target embeddings
                target_embeddings = self.target_bert.embeddings(generated)
                target_features = target_embeddings + self.pos_encoding[:, :target_length, :]
                
                # Add noise level encoding
                noise_embedding = torch.full((batch_size, target_length, 1), 
                                           noise_level, device=device)
                target_features = torch.cat([target_features, noise_embedding], dim=-1)
                
                # Project back to original dimension
                if not hasattr(self, 'noise_proj'):
                    self.noise_proj = nn.Linear(self.target_dim + 1, self.target_dim).to(device)
                target_features = self.noise_proj(target_features)
                
                # Pass through decoder blocks
                for decoder_block in self.decoder_blocks:
                    target_features, _ = decoder_block(
                        target_features,
                        source_features,
                        ~target_mask,
                        ~source_mask if source_mask is not None else None
                    )
                
                # Predict denoised tokens
                logits = self.output_projection(target_features)
                step_temperature = temperature * (noise_level + 0.1)
                scaled_logits = logits / step_temperature
                
                # Sample tokens
                if step < num_denoising_steps - 1:
                    probs = F.softmax(scaled_logits, dim=-1)
                    predicted_tokens = torch.multinomial(
                        probs.view(-1, probs.size(-1)), 1
                    ).view(batch_size, target_length)
                else:
                    predicted_tokens = torch.argmax(scaled_logits, dim=-1)
                
                # Update tokens (preserve special tokens)
                mask_update = torch.ones_like(generated, dtype=torch.bool)
                mask_update[:, 0] = False
                mask_update[:, -1] = False
                
                generated = torch.where(mask_update, predicted_tokens, generated)
            
        return generated


class TranslationDataset(Dataset):
    """기존 번역 데이터셋 (하위 호환성 유지)"""
    def __init__(self, source_texts, target_texts, source_tokenizer, target_tokenizer, max_length=128):
        self.source_texts = source_texts
        self.target_texts = target_texts
        self.source_tokenizer = source_tokenizer
        self.target_tokenizer = target_tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.source_texts)
    
    def __getitem__(self, idx):
        source_encoding = self.source_tokenizer(
            self.source_texts[idx],
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        target_encoding = self.target_tokenizer(
            self.target_texts[idx],
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'source_ids': source_encoding['input_ids'].squeeze(),
            'source_mask': source_encoding['attention_mask'].squeeze(),
            'target_ids': target_encoding['input_ids'].squeeze(),
            'target_mask': target_encoding['attention_mask'].squeeze()
        }


class MultilingualTranslationDataset(Dataset):
    """다국어 번역 데이터셋 - 언어별 토크나이저 자동 선택"""
    def __init__(self, data_samples, source_tokenizers, target_tokenizer, max_length=128):
        """
        Args:
            data_samples: List of dictionaries with keys: 'src_txt', 'tgt_txt', 'src_lang', 'tgt_lang'
            source_tokenizers: Dict of {lang_code: tokenizer} for source languages
            target_tokenizer: Target language tokenizer (fixed)
            max_length: Maximum sequence length
        """
        self.data_samples = data_samples
        self.source_tokenizers = source_tokenizers
        self.target_tokenizer = target_tokenizer
        self.max_length = max_length
        
        # 지원하는 언어 확인
        supported_langs = set(source_tokenizers.keys())
        data_langs = set(sample['src_lang'] for sample in data_samples)
        unsupported_langs = data_langs - supported_langs
        
        if unsupported_langs:
            print(f"Warning: 지원하지 않는 언어가 포함되어 있습니다: {unsupported_langs}")
            # 지원하지 않는 언어 데이터 필터링
            self.data_samples = [
                sample for sample in data_samples 
                if sample['src_lang'] in supported_langs
            ]
            print(f"필터링 후 데이터 개수: {len(self.data_samples)}")
    
    def __len__(self):
        return len(self.data_samples)
    
    def __getitem__(self, idx):
        sample = self.data_samples[idx]
        
        source_lang = sample['src_lang']
        source_text = sample['src_txt']
        target_text = sample['tgt_txt']
        
        # 언어에 맞는 토크나이저 선택
        source_tokenizer = self.source_tokenizers[source_lang]
        
        # 토크나이징
        source_encoding = source_tokenizer(
            source_text,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        target_encoding = self.target_tokenizer(
            target_text,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'source_ids': source_encoding['input_ids'].squeeze(),
            'source_mask': source_encoding['attention_mask'].squeeze(),
            'target_ids': target_encoding['input_ids'].squeeze(),
            'target_mask': target_encoding['attention_mask'].squeeze(),
            'source_lang': source_lang
        }


def train_model(model, train_loader, num_epochs=10, lr=1e-4, device='cuda'):
    """기존 DualBERTTranslator용 학습 함수 (하위 호환성 유지)"""
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=model.target_tokenizer.pad_token_id)
    
    # Learning rate scheduler (cosine annealing like in diffusion models)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        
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
            loss = criterion(logits.reshape(-1, logits.size(-1)), target_output.reshape(-1))
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")
        
        # Optional: Unfreeze BERT params after few epochs
        if epoch == num_epochs // 3:
            print("Unfreezing BERT parameters for fine-tuning...")
            model.unfreeze_bert_params()
            # Reduce learning rate for BERT params
            optimizer = torch.optim.AdamW([
                {'params': model.source_bert.parameters(), 'lr': lr * 0.1},
                {'params': model.target_bert.parameters(), 'lr': lr * 0.1},
                {'params': model.decoder_blocks.parameters(), 'lr': lr},
                {'params': model.output_projection.parameters(), 'lr': lr}
            ])


def train_multilingual_model(model, train_loader, num_epochs=10, lr=1e-4, device='cuda'):
    """MultiBERTTranslator용 다국어 학습 함수"""
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=model.target_tokenizer.pad_token_id)
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        lang_stats = {}  # 언어별 통계
        
        for batch in train_loader:
            source_ids = batch['source_ids'].to(device)
            source_mask = batch['source_mask'].to(device)
            target_ids = batch['target_ids'].to(device)
            target_mask = batch['target_mask'].to(device)
            source_langs = batch['source_lang']  # 배치의 언어 정보
            
            # 배치 내 모든 샘플이 같은 언어인지 확인 (배치 효율성을 위해)
            if len(set(source_langs)) > 1:
                # 언어가 섞여있는 경우 샘플별로 처리
                batch_loss = 0
                for i in range(len(source_langs)):
                    sample_source_ids = source_ids[i:i+1]
                    sample_source_mask = source_mask[i:i+1]
                    sample_target_ids = target_ids[i:i+1]
                    sample_target_mask = target_mask[i:i+1]
                    sample_lang = source_langs[i]
                    
                    # Shift target for teacher forcing
                    target_input = sample_target_ids[:, :-1]
                    target_output = sample_target_ids[:, 1:]
                    target_mask_input = sample_target_mask[:, :-1]
                    
                    # Forward pass
                    logits, _ = model(sample_source_ids, sample_source_mask, target_input, target_mask_input, sample_lang)
                    
                    # Calculate loss
                    loss = criterion(logits.reshape(-1, logits.size(-1)), target_output.reshape(-1))
                    batch_loss += loss
                    
                    # 언어별 통계 업데이트
                    if sample_lang not in lang_stats:
                        lang_stats[sample_lang] = {'loss': 0, 'count': 0}
                    lang_stats[sample_lang]['loss'] += loss.item()
                    lang_stats[sample_lang]['count'] += 1
                
                batch_loss = batch_loss / len(source_langs)
            else:
                # 모든 샘플이 같은 언어인 경우 배치로 처리
                batch_lang = source_langs[0]
                
                # Shift target for teacher forcing
                target_input = target_ids[:, :-1]
                target_output = target_ids[:, 1:]
                target_mask_input = target_mask[:, :-1]
                
                # Forward pass
                logits, _ = model(source_ids, source_mask, target_input, target_mask_input, batch_lang)
                
                # Calculate loss
                batch_loss = criterion(logits.reshape(-1, logits.size(-1)), target_output.reshape(-1))
                
                # 언어별 통계 업데이트
                if batch_lang not in lang_stats:
                    lang_stats[batch_lang] = {'loss': 0, 'count': 0}
                lang_stats[batch_lang]['loss'] += batch_loss.item()
                lang_stats[batch_lang]['count'] += 1
            
            # Backward pass
            optimizer.zero_grad()
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += batch_loss.item()
        
        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        
        # 에포크 결과 출력
        print(f"Epoch {epoch+1}/{num_epochs}, Overall Loss: {avg_loss:.4f}")
        
        # 언어별 통계 출력
        for lang, stats in lang_stats.items():
            avg_lang_loss = stats['loss'] / stats['count']
            print(f"  {lang}: Loss {avg_lang_loss:.4f} (Samples: {stats['count']})")
        
        # BERT 파라미터 언프리즈
        if epoch == num_epochs // 3:
            print("Unfreezing BERT parameters for fine-tuning...")
            model.unfreeze_bert_params()
            
            # 언어별 BERT 파라미터와 디코더 파라미터에 다른 학습률 적용
            param_groups = []
            
            # Source BERT 파라미터들 (언어별로 낮은 학습률)
            for lang in model.source_berts:
                param_groups.append({
                    'params': model.source_berts[lang].parameters(), 
                    'lr': lr * 0.1
                })
            
            # Target BERT 파라미터들
            param_groups.append({
                'params': model.target_bert.parameters(), 
                'lr': lr * 0.1
            })
            
            # Decoder와 projection 파라미터들
            param_groups.append({
                'params': model.decoder_blocks.parameters(), 
                'lr': lr
            })
            param_groups.append({
                'params': model.output_projection.parameters(), 
                'lr': lr
            })
            
            optimizer = torch.optim.AdamW(param_groups)