from dataset import make_grpo_data_module
from params import GRPOArguments, parse_training_args
from train.setup_model import setup_model
from train.train_utils import train_and_save
from trainer import QwenGRPOTrainer
from utils import load_reward_funcs


def train():
    model_args, data_args, training_args = parse_training_args(GRPOArguments)
    model, processor, _ = setup_model(model_args, data_args, training_args, "grpo")
    processor.tokenizer.padding_side = "left"
    data_module = make_grpo_data_module(
        model_id=model_args.model_id, processor=processor, data_args=data_args
    )
    trainer = QwenGRPOTrainer(
        model=model,
        processing_class=processor,
        args=training_args,
        reward_funcs=load_reward_funcs("train.reward_funcs"),
        **data_module,
    )
    train_and_save(trainer)


if __name__ == "__main__":
    train()
