# Bengali ASR Training with Wav2Vec2

A comprehensive Bengali Automatic Speech Recognition (ASR) system built using Facebook's Wav2Vec2-Large-XLSR-53 model, fine-tuned on Bengali speech data from OpenSLR.

## 🎯 Project Overview

This project implements a state-of-the-art Bengali ASR system by fine-tuning the multilingual Wav2Vec2-Large-XLSR-53 model on Bengali speech data. The model achieves high-quality speech-to-text conversion for Bengali language audio inputs.

### Key Features

- **Pre-trained Foundation**: Built on Facebook's Wav2Vec2-Large-XLSR-53 multilingual model
- **Large Dataset**: Trained on 127,565 Bengali audio samples from OpenSLR
- **CTC Loss**: Uses Connectionist Temporal Classification for sequence alignment
- **Custom Tokenizer**: Bengali-specific vocabulary with 148 tokens
- **GPU Optimized**: Supports CUDA acceleration with mixed precision training

## 📊 Dataset

The project uses the Bengali ASR dataset from [OpenSLR Resource 53](https://www.openslr.org/53/):

- **Total Samples**: 127,565 audio recordings
- **Format**: FLAC audio files with corresponding transcriptions
- **Split**: 100,000 training samples, remaining for validation/testing
- **Audio Quality**: 16kHz sampling rate
- **Language**: Bengali (বাংলা)

## 🏗️ Model Architecture

### Base Model
- **Foundation**: `facebook/wav2vec2-large-xlsr-53`
- **Architecture**: Wav2Vec2ForCTC with 24 transformer layers
- **Parameters**: ~300M parameters
- **Feature Extractor**: 7-layer CNN with layer normalization
- **Encoder**: 24-layer transformer with 1024 hidden dimensions

### Training Configuration
```python
- Batch Size: 16 per device (with gradient accumulation steps: 4)
- Learning Rate: 4e-4
- Epochs: 30
- Optimizer: AdamW with warmup (360 steps)
- Precision: Mixed precision (FP16)
- Dropout: 0.1 (attention and hidden layers)
- Gradient Checkpointing: Enabled
```

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- CUDA-compatible GPU (recommended)
- 24GB+ GPU memory for training

### Installation

1. **Clone the repository**:
```bash
git clone https://github.com/shourovj/benagli_asr_training.git
cd wav2vec2
```

2. **Set up virtual environment**:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. **Install dependencies**:
```bash
uv pip install accelerate datasets evaluate jiwer librosa numpy pandas transformers torch torchaudio
```

### Dataset Setup

1. **Download Bengali ASR data**:
```bash
# Download the dataset files (example for first file)
wget https://www.openslr.org/resources/53/asr_bengali_1.zip
# Extract to voice/ directory
unzip asr_bengali_1.zip -d voice/
```

2. **Prepare data structure**:
```
voice/
└── asr_bengali/
    ├── all_data/
    │   ├── 00/
    │   ├── 01/
    │   └── ...
    └── utt_spk_text.tsv
```

## 🎓 Training

### Run Training Notebook

The main training process is implemented in `train.ipynb`. Key steps include:

1. **Data Loading & Preprocessing**:
   - Load TSV file with audio paths and transcriptions
   - Convert audio files to appropriate format
   - Create train/validation splits

2. **Tokenizer Setup**:
   - Extract unique characters from Bengali text
   - Create vocabulary with special tokens
   - Configure Wav2Vec2 processor

3. **Model Configuration**:
   - Load pre-trained Wav2Vec2-Large-XLSR-53
   - Freeze feature extractor
   - Configure CTC head for Bengali vocabulary

4. **Training Loop**:
   - Mixed precision training with gradient accumulation
   - Evaluation every 500 steps
   - Model checkpointing and logging

### Training Arguments
```python
TrainingArguments(
    output_dir="ASR_models/wav2vec2-large-xlsr-bengali",
    group_by_length=True,
    per_device_train_batch_size=16,
    gradient_accumulation_steps=4,
    eval_strategy="steps",
    num_train_epochs=30,
    fp16=True,
    save_steps=500,
    eval_steps=500,
    learning_rate=4e-4,
    warmup_steps=360,
    save_total_limit=2,
)
```

## 📈 Evaluation Metrics

The model is evaluated using:

- **Word Error Rate (WER)**: Primary metric for ASR quality
- **Character Error Rate (CER)**: Character-level accuracy measurement

Evaluation is performed using the `jiwer` library for robust WER/CER computation.

## 🔧 Usage

### Loading Trained Model

```python
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import torch
import torchaudio

# Load model and processor
model = Wav2Vec2ForCTC.from_pretrained("ASR_models/new_wav2vec2-large-xlsr-bengali/checkpoint-3750")
processor = Wav2Vec2Processor.from_pretrained("ASR_models/wav2vec2-large-xlsr-bengali")

# Move to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
```

### Inference Example

```python
def transcribe_audio(audio_path):
    # Load and preprocess audio
    speech_array, sampling_rate = torchaudio.load(audio_path)
    resampler = torchaudio.transforms.Resample(sampling_rate, 16000)
    speech = resampler(speech_array).squeeze().numpy()
    
    # Process with model
    inputs = processor(speech, sampling_rate=16000, return_tensors="pt", padding=True)
    
    with torch.no_grad():
        logits = model(inputs.input_values.to(device), 
                      attention_mask=inputs.attention_mask.to(device)).logits
    
    # Decode predictions
    pred_ids = torch.argmax(logits, dim=-1)
    transcription = processor.batch_decode(pred_ids)[0]
    
    return transcription

# Example usage
transcription = transcribe_audio("path/to/bengali_audio.wav")
print(f"Transcription: {transcription}")
```

## 📁 Project Structure

```
wav2vec2/
├── ASR_models/                 # Trained model checkpoints
│   ├── wav2vec2-large-xlsr-bengali/    # Processor and tokenizer
│   └── new_wav2vec2-large-xlsr-bengali/ # Model checkpoints
├── voice/                      # Dataset directory
│   └── asr_bengali/           # Bengali audio data
├── train.ipynb                # Main training notebook
├── main.py                    # Entry point script
├── pyproject.toml            # Project configuration
├── vocab.json                # Bengali vocabulary
└── README.md                 # This file
```

## 🔍 Technical Details

### Audio Preprocessing
- **Sampling Rate**: 16kHz (resampled if necessary)
- **Format**: FLAC input, converted to numpy arrays
- **Normalization**: Automatic via Wav2Vec2 feature extractor

### Text Preprocessing
- **Character Filtering**: Removes punctuation and special characters
- **Case Normalization**: Converts to lowercase
- **Vocabulary Size**: 148 unique Bengali characters and tokens

### Memory Optimization
- **Gradient Checkpointing**: Reduces memory usage during training
- **Mixed Precision**: FP16 training for faster computation
- **Batch Grouping**: Groups similar-length sequences for efficiency

## 🚨 Known Issues

1. **CUDA Memory**: Training requires significant GPU memory (24GB+ recommended)
2. **Dataset Size**: Large dataset requires substantial storage space
3. **Training Time**: Full training takes several hours on high-end GPUs

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.

## 📄 License

This project is licensed under the MIT License. See the dataset license from OpenSLR for data usage terms.

## 🙏 Acknowledgments

- **Facebook AI**: For the Wav2Vec2 pre-trained models
- **OpenSLR**: For providing the Bengali ASR dataset
- **Hugging Face**: For the Transformers library and model hosting

## 📚 References

- [Wav2Vec2 Paper](https://arxiv.org/abs/2006.11477)
- [OpenSLR Bengali Dataset](https://www.openslr.org/53/)
- [Hugging Face Wav2Vec2 Documentation](https://huggingface.co/docs/transformers/model_doc/wav2vec2)

---

**Note**: This project is for research and educational purposes. For production use, consider additional optimization and testing.
