import warnings
warnings.filterwarnings("ignore")

from transformers import AutoTokenizer, AutoModelForMaskedLM


def get_extractor(args):
    """Load the Nuwa-RNA encoder and tokenizer for secondary structure fine-tuning."""
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        cache_dir=args.cache_dir,
        model_max_length=args.model_max_length,
        padding_side="right",
        trust_remote_code=True,
    )

    print(f'Loading Nüwa-RNA encoder from {args.model_name_or_path}')
    base_model = AutoModelForMaskedLM.from_pretrained(
        args.model_name_or_path,
        cache_dir=args.cache_dir,
        trust_remote_code=True,
    )

    if hasattr(base_model, 'bert'):
        extractor = base_model.bert
    elif hasattr(base_model, 'model'):
        extractor = base_model.model
    else:
        extractor = base_model
    extractor.config = base_model.config

    print(tokenizer)
    return extractor, tokenizer
