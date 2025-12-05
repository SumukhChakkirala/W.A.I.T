from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

model_id = "microsoft/phi-2"
adapter_path = r"C:\Users\Sumukh\Documents\W.A.I.T\phi2_lora"

print("Loading base model...")
tokenizer = AutoTokenizer.from_pretrained(adapter_path)
base_model = AutoModelForCausalLM.from_pretrained(model_id, device_map="cpu")

print("Loading W.A.I.T. adapter...")
model = PeftModel.from_pretrained(base_model, adapter_path)

print("Ready! Testing...\n")
prompt = "<|user|>W.A.I.T, are you online?<|end|><|assistant|>"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=100, do_sample=True, temperature=0.7)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)

# Only keep the first assistant reply
if "<|assistant|>" in response:
    response = response.split("<|assistant|>", 1)[1]
if "<|end|>" in response:
    response = response.split("<|end|>", 1)[0]

print(response.strip())