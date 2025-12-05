# finetune.py
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
import logging

def main():
    logging.basicConfig(level=logging.INFO)

    model_id = "microsoft/phi-2"

    print("Loading tokenizer and base model (cpu)...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="cpu")

    print("Applying LoRA...")
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj","v_proj"],
        lora_dropout=0.05
    )
    model = get_peft_model(model, lora_config)

    print("Loading dataset train.jsonl ...")
    ds = load_dataset("json", data_files="train.jsonl")["train"]

    def format_chat(example):
        text = ""
        for msg in example["messages"]:
            if msg["role"] == "user":
                text += "<|user|>" + msg["content"] + "<|end|>"
            else:
                text += "<|assistant|>" + msg["content"] + "<|end|>"
        t = tokenizer(text, truncation=True, max_length=1024, padding="max_length")
        t["labels"] = t["input_ids"].copy()
        return t

    ds = ds.map(format_chat, remove_columns=["messages"])

    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    args = TrainingArguments(
        output_dir="phi2_lora",
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=32,
        logging_steps=20,
        save_total_limit=2,
        fp16=False,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        data_collator=collator,
        train_dataset=ds,
    )

    print("Starting training...")
    trainer.train()
    print("Saving adapter and tokenizer...")
    model.save_pretrained("phi2_lora")
    tokenizer.save_pretrained("phi2_lora")
    print("Done.")

if __name__ == "__main__":
    main()
