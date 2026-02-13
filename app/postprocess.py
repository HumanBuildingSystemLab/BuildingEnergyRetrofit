import re
from .name_mapping import NAME_MAPPING

def standardize_name(raw_name):
    clean_key = raw_name.strip().lower()
    for key, full_name in NAME_MAPPING.items():
        if key in clean_key:
            return full_name
    return raw_name.capitalize()

def parse_line_data(line):
    parts = line.split(':', 1)
    if len(parts) < 2:
        return None

    raw_name = parts[0].strip()
    data_part = parts[1].strip()
    final_name = standardize_name(raw_name)

    co2 = re.search(r"CO2 reduction:\s*([\d\.]+)", data_part)
    energy = re.search(r"Energy reduction:\s*([\d\.]+)", data_part)
    cost = re.search(r"Cost:\s*\$?([\d\.]+)", data_part)
    payback = re.search(r"Payback:\s*([\d\.]+)", data_part)

    return {
        "name": final_name,
        "co2": co2.group(1) if co2 else "?",
        "energy": energy.group(1) if energy else "?",
        "cost": f"${float(cost.group(1)):,.2f}" if cost else "?",
        "payback": f"{float(payback.group(1)):.0f} years" if payback else "Unknown"
    }

def post_process_output(text):
    sections = text.split("Top 3 shortest payback measures:")
    co2_section = sections[0]
    payback_section = sections[1] if len(sections) > 1 else ""

    co2_lines = [l.strip() for l in co2_section.split('\n') if "CO2 reduction:" in l]
    payback_lines = [l.strip() for l in payback_section.split('\n') if "CO2 reduction:" in l]

    co2_data = [parse_line_data(re.sub(r"^\d+\)\s*", "", l)) for l in co2_lines]
    payback_data = [parse_line_data(re.sub(r"^\d+\)\s*", "", l)) for l in payback_lines]

    return co2_data, payback_data
