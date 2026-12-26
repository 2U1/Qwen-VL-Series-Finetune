from dataset import make_classification_data_module
from params import CLSArguments, parse_training_args
from train.setup_model import setup_model
from train.train_utils import train_and_save
from trainer import QwenCLSTrainer
from loss import get_loss_function
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import EarlyStoppingCallback


def compute_metrics(pred):
    preds = pred.predictions.argmax(axis=-1)
    labels = pred.label_ids
    acc     = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted")
    return {
        "acc": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }



def train():
    model_args, data_args, training_args = parse_training_args(CLSArguments)
    model, processor, _ = setup_model(model_args, data_args, training_args, "cls")
    data_module = make_classification_data_module(
        model_id=model_args.model_id, processor=processor, data_args=data_args
    )
    samples_per_class = data_module.pop("samples_per_class")
    if len(samples_per_class) != training_args.num_labels:
        raise ValueError(f"Expected --num_labels {len(samples_per_class)} for the classification label map.")
    loss_fn = get_loss_function(training_args, samples_per_class=samples_per_class)
    base = model.get_base_model() if training_args.lora_enable else model
    base.loss_fn = loss_fn.to(model.dtype)
    callbacks = []
    if training_args.early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(
            early_stopping_patience=training_args.early_stopping_patience,
            early_stopping_threshold=training_args.early_stopping_threshold,
        ))
    trainer = QwenCLSTrainer(
        model=model,
        processing_class=processor,
        args=training_args,
        callbacks=callbacks,
        compute_metrics=compute_metrics,
        **data_module,
    )
    train_and_save(trainer)


if __name__ == "__main__":
    train()
