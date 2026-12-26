from dataset import make_supervised_data_module
from params import TrainingArguments, parse_training_args
from train.setup_model import setup_model
from train.train_utils import train_and_save
from trainer import QwenSFTTrainer


def train():
    model_args, data_args, training_args = parse_training_args(TrainingArguments)
    model, processor, _ = setup_model(model_args, data_args, training_args, "sft")
    data_module = make_supervised_data_module(
        model_id=model_args.model_id, processor=processor, data_args=data_args
    )
    trainer = QwenSFTTrainer(
        model=model,
        processing_class=processor,
        args=training_args,
        **data_module,
    )
    train_and_save(trainer)


if __name__ == "__main__":
    train()
