import tkinter as tk
from tkinter import scrolledtext, messagebox, font
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ================== MODEL CONFIG ==================
BASE_MODEL_PATH = "Qwen/Qwen3-8B-Base"
LORA_PATH = "Humanbuildingsystemlab/qwen3-8b-retrofit-lora"

tokenizer = None
model = None

# ================== NAME MAPPING ==================
NAME_MAPPING = {
    "pv": "Photovoltaic (PV) installation",
    "photovoltaic": "Photovoltaic (PV) installation",
    "wall insulation": "Wall insulation",
    "window upgrade": "Window replacement",
    "window replacement": "Window replacement",
    "roof and ceiling insulation": "Roof and ceiling insulation",
    "roof insulation": "Roof and ceiling insulation",
    "air sealing": "Air sealing",
    "water heater upgrade": "Water-heater upgrade",
    "waterheater": "Water-heater upgrade",
    "hvac upgrade": "HVAC upgrade",
    "hvac": "HVAC upgrade",
    "lighting upgrade": "Lighting replacement",
    "lighting": "Lighting replacement",
    "appliance upgrade": "Appliance upgrade"
}

# ================== MODEL LOADING ==================
def load_model():
    global tokenizer, model
    try:
        status_var.set("Loading model...")
        root.update_idletasks()

        device = "cuda" if torch.cuda.is_available() else "cpu"

        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)

        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_PATH,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )

        model = PeftModel.from_pretrained(base_model, LORA_PATH)
        model = model.merge_and_unload()
        model.eval()

        status_var.set(f"Model loaded. Device: {device}")
    except Exception as e:
        messagebox.showerror("Error", f"Error loading model:\n{e}")
        status_var.set("Error when loading model.")

# ================== PROMPT ==================
def build_prompt(user_desc: str) -> str:
    return (
        "You are an AI assistant specialized in residential energy retrofits for U.S. homes.\n"
        "Identify:\n"
        "1) Top 3 retrofit measures for maximum CO2 reduction.\n"
        "2) Top 3 retrofit measures for shortest payback year.\n\n"
        "Strict output format:\n"
        "Top 3 CO2 reduction measures:\n"
        "1) <name>: CO2 reduction: <number> kg; Energy reduction: <number> GJ; "
        "Cost: <number> USD; Payback: <number> years\n\n"
        "Top 3 shortest payback measures:\n"
        "1) <name>: CO2 reduction: <number> kg; Energy reduction: <number> GJ; "
        "Cost: <number> USD; Payback: <number> years\n\n"
        f"House description:\n{user_desc.strip()}\n"
    )

# ================== PARSING ==================
def standardize_name(raw_name):
    clean_key = raw_name.strip().lower()
    for key, full_name in NAME_MAPPING.items():
        if key == clean_key or key in clean_key:
            return full_name
    return raw_name.capitalize()

def parse_line_data(line):
    parts = line.split(':', 1)
    if len(parts) < 2:
        return None

    raw_name = parts[0].strip()
    data_part = parts[1].strip()
    final_name = standardize_name(raw_name)

    co2_match = re.search(r"CO2 reduction:\s*([\d\.]+)", data_part)
    energy_match = re.search(r"Energy reduction:\s*([\d\.]+)", data_part)
    cost_match = re.search(r"Cost:\s*\$?([\d\.]+)", data_part)
    payback_match = re.search(r"Payback:\s*([\d\.|null|NULL]+)", data_part)

    co2_val = co2_match.group(1) if co2_match else "??"
    energy_val = energy_match.group(1) if energy_match else "??"

    cost_str = "??"
    if cost_match:
        try:
            val = float(cost_match.group(1))
            cost_str = f"${val:,.2f}"
        except:
            cost_str = cost_match.group(1)

    payback_str = "Investment unlikely to be recovered"
    raw_payback_val = 9999

    if payback_match:
        p = payback_match.group(1).lower()
        if "null" not in p:
            try:
                val = float(p)
                if 0 <= val <= 100:
                    payback_str = f"{val:.0f} years"
                    raw_payback_val = val
            except:
                pass

    return {
        "name": final_name,
        "co2": co2_val,
        "energy": energy_val,
        "cost": cost_str,
        "payback_str": payback_str,
        "payback_raw": raw_payback_val
    }

def post_process_output(full_text, user_prompt):
    if full_text.startswith(user_prompt):
        content = full_text[len(user_prompt):]
    else:
        content = full_text

    split_marker = "Top 3 shortest payback measures:"
    parts = content.split(split_marker)

    co2_section = parts[0]
    payback_section = parts[1] if len(parts) > 1 else ""

    co2_lines = [l.strip() for l in co2_section.split("\n") if "CO2 reduction:" in l]
    payback_lines = [l.strip() for l in payback_section.split("\n") if "CO2 reduction:" in l]

    co2_data = []
    payback_data = []

    for line in co2_lines:
        clean_l = re.sub(r"^\d+\)\s*", "", line)
        d = parse_line_data(clean_l)
        if d: co2_data.append(d)

    for line in payback_lines:
        clean_l = re.sub(r"^\d+\)\s*", "", line)
        d = parse_line_data(clean_l)
        if d: payback_data.append(d)

    payback_data.sort(key=lambda x: x["payback_raw"])
    return co2_data, payback_data

# ================== GENERATE ==================
def generate_response():
    try:
        user_desc = text_input.get("1.0", tk.END).strip()
        if not user_desc:
            return

        status_var.set("Generating...")
        root.update_idletasks()

        prompt = build_prompt(user_desc)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.2,
                top_p=0.9,
                do_sample=False
            )

        full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        co2_data, payback_data = post_process_output(full_text, prompt)
        display_results(co2_data, payback_data)

        status_var.set("")

    except Exception as e:
        messagebox.showerror("Error", str(e))
        status_var.set("Error")

# ================== DISPLAY ==================
def display_results(co2_data, payback_data):
    text_output.delete("1.0", tk.END)

    text_output.insert(tk.END, "Top-3 measures for reducing CO2 emissions:\n", "header")

    for i, item in enumerate(co2_data):
        text_output.insert(tk.END, f"({i+1}) {item['name']}\n", "name")
        text_output.insert(tk.END, f"   • CO2 emission reduction per year: {item['co2']} kg\n")
        text_output.insert(tk.END, f"   • Energy reduction per year: {item['energy']} GJ\n")
        text_output.insert(tk.END, f"   • Estimated Installation Cost: {item['cost']}\n")
        text_output.insert(tk.END, f"   • Time to earn back the cost: {item['payback_str']}\n\n")

    text_output.insert(tk.END, "\nTop-3 measures with the quickest financial return:\n", "header")

    for i, item in enumerate(payback_data):
        text_output.insert(tk.END, f"({i+1}) {item['name']}\n", "name")
        text_output.insert(tk.END, f"   • Estimated Installation Cost: {item['cost']}\n")
        text_output.insert(tk.END, f"   • Time to earn back the cost: {item['payback_str']}\n")
        text_output.insert(tk.END, f"   • CO2 emission reduction per year: {item['co2']} kg\n")
        text_output.insert(tk.END, f"   • Energy reduction per year: {item['energy']} GJ\n\n")

# ================== GUI ==================
root = tk.Tk()
root.title("Retrofit AI Agent")
root.geometry("850x850")

base_font = font.Font(family="Arial", size=10)
bold_font = font.Font(family="Arial", size=10, weight="bold")
header_font = font.Font(family="Arial", size=12, weight="bold")

frame = tk.Frame(root, padx=20, pady=20)
frame.pack(fill=tk.BOTH, expand=True)

tk.Label(frame, text="Enter House Description:", font=bold_font).pack(anchor="w")
text_input = scrolledtext.ScrolledText(frame, height=5, wrap=tk.WORD, font=base_font)
text_input.pack(fill=tk.X, pady=(5, 10))

tk.Button(frame, text="Generate Recommendations", command=generate_response, font=bold_font).pack(fill=tk.X)

tk.Label(frame, text="Recommended Measures:", font=bold_font).pack(anchor="w", pady=(15, 0))
text_output = scrolledtext.ScrolledText(frame, height=30, wrap=tk.WORD, font=base_font)
text_output.pack(fill=tk.BOTH, expand=True)

text_output.tag_config("header", font=header_font, foreground="#2E75B6")
text_output.tag_config("name", font=bold_font)

status_var = tk.StringVar(value="Initializing...")
tk.Label(root, textvariable=status_var, anchor="w", fg="blue", font=("Arial", 9)).pack(fill=tk.X, padx=20)

root.after(100, load_model)
root.mainloop()

