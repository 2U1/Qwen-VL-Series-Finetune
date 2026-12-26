from dataset import make_dpo_data_module
from params import DPOArguments, parse_training_args
from train.setup_model import setup_model
from train.train_utils import train_and_save
from trainer import QwenDPOTrainer


def train():
    model_args, data_args, training_args = parse_training_args(DPOArguments)
    model, processor, ref_model = setup_model(model_args, data_args, training_args, "dpo")
    training_args.loss_type = training_args.dpo_loss
    data_module = make_dpo_data_module(
        model_id=model_args.model_id, processor=processor, data_args=data_args
    )
    trainer = QwenDPOTrainer(
        model=model,
        processing_class=processor,
        args=training_args,
        ref_model=ref_model,
        **data_module,
    )
    train_and_save(trainer)


if __name__ == "__main__":
    train()
