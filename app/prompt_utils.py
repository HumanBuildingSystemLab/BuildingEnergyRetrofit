def build_prompt(user_desc: str) -> str:
    return (
        "You are an AI assistant specialized in residential energy retrofits for U.S. homes.\n"
        "Identify:\n"
        "1) Top 3 retrofit measures for maximum CO2 reduction.\n"
        "2) Top 3 retrofit measures for shortest payback year.\n\n"
        "Strict output format:\n\n"
        "Top 3 CO2 reduction measures:\n"
        "1) <name>: CO2 reduction: <number> kg; Energy reduction: <number> GJ; Cost: <number> USD; Payback: <number> years\n"
        "2) ...\n"
        "3) ...\n\n"
        "Top 3 shortest payback measures:\n"
        "1) ...\n"
        "2) ...\n"
        "3) ...\n\n"
        f"House description:\n{user_desc.strip()}\n"
    )
