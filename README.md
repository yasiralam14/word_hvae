# Word HVAE

Word HVAE is a text-based Hierarchical Variational Autoencoder (HVAE) implemented in PyTorch. It utilizes a pre-trained DistilRoBERTa model as an inference network (encoder) and a GPT-2 auto-regressive model as the generative network (decoder). This architecture maps discrete sentences into a continuous latent space and reconstructs them, allowing for rich generative modeling of text.

## Features

- **Hierarchical VAE Architecture:** Employs DistilRoBERTa to encode sentences and GPT-2 for robust, auto-regressive decoding.
- **Dual Tokenization:** Uses a custom `DualTokenizerDataset` to handle both DistilRoBERTa tokenization for the encoder and GPT-2 tokenization for the decoder simultaneously.
- **Advanced Learning Rate Scheduling:** Implements linear warmup followed by cosine annealing decay.
- **Weights & Biases Integration:** Fully integrated with W&B for seamless tracking of training loss, learning rates, KL divergence, and model checkpoints.
- **Custom Loss Functions:** Includes tailored loss components like `kl_loss_standard` for reliable latent space structuring.

## Project Structure

```
word_hvae/
└── ht_hvae/
    └── HVAE/
        ├── data/           # Dataset loaders, dual tokenization, collate functions
        ├── evaluations/    # Evaluation scripts and metrics
        ├── inference/      # Inference utilities for text generation
        ├── loss/           # Custom loss modules for the VAE objective
        ├── model/          # Neural network architectures (encoders, decoders, priors)
        ├── train/          # Training scripts and epoch runners
        ├── utils/          # Helper functions (checkpointing, hyperparameters, etc.)
        └── pyproject.toml  # Python project configuration
```

## Requirements

The project uses Python 3.10+ and the following primary dependencies:

- `torch`
- `transformers`
- `sentence-transformers`
- `scikit-learn`
- `pandas`
- `numpy`
- `tqdm`
- `wandb`
- `nltk`

To install the module and its dependencies locally, you can run:
```bash
cd ht_hvae/HVAE
pip install -e .
```

## Usage

### Training

To begin training the model, use the main training script. Ensure you have the required dataset accessible (e.g., a `.parquet` file configured in the script).

```bash
cd ht_hvae/HVAE/train
python train.py
```

The script will:
1. Load the text data and initialize the dual tokenizers.
2. Setup the target DistilRoBERTa and GPT-2 models.
3. Configure the optimizers and learning rate schedulers.
4. Log metrics to your W&B account.

### Resuming Training

The training script automatically supports resuming from Weights & Biases artifacts. Ensure `RESUME_TRAINING = True` and that `WANDB_ARTIFACT_PATH` is correctly set in `train.py`.

## License
MIT License
