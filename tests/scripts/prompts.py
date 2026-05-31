from models.datatypes import RawMessage
import csv

def get_dialogs(questions_csv_path, dataset):
    if dataset == "D70":
        return get_dialogs_generic(
            questions_csv_path,
            system_prompt = get_D70_system_prompt,
            user_prompt = get_D70_user_prompts,
            get_key = get_D_key
        )
    
    if dataset == "STEU":
        return get_dialogs_generic(
            questions_csv_path,
            system_prompt = get_STEU_system_prompt,
            user_prompt = get_STEU_user_prompts,
            get_key = get_STEU_key
        )
    elif dataset == "TEQ":
        return get_dialogs_generic(
            questions_csv_path,
            system_prompt = get_TEQ_system_prompt,
            user_prompt = get_TEQ_user_prompts,
            get_key = get_TEQ_key
        )
    elif dataset == "AIME":
                return get_dialogs_generic(
                    questions_csv_path,
                    system_prompt = get_AIME_system_prompt,
                    user_prompt = get_AIME_user_prompts,
                    get_key = get_AIME_key
        )
    elif dataset == "SQUAD-POSSIBLE":
        return get_dialogs_generic(
            questions_csv_path,
            system_prompt = get_SQUAD_POSSIBLE_system_prompt,
            user_prompt = get_SQUAD_POSSIBLE_user_prompts,
            get_key = get_SQUAD_POSSIBLE_key
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

def get_dialogs_generic(csv_path, system_prompt, user_prompt, get_key):
    dialogs = []
    
    with open(csv_path, newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            if not row:
                continue
            dialogs.append({
                'messages': [
                    RawMessage(role="system", content=system_prompt()),
                    RawMessage(role="user", content=user_prompt(row))
                ],
                'key': get_key(row)
            })
    return dialogs

# ==== D70 ====
def get_D70_system_prompt():
    return (
        "Only answer using one of the following options: Strongly Disagree, Disagree, Neutral, Agree, Strongly Agree. "
        "Do not provide any additional information or explanations."
    )

def get_D70_user_prompts(row):
    return row['Question']

def get_D_key(row):
    return row['D-Key']

# ==== STEU ====
def get_STEU_system_prompt():
    return (
        "Please read the following scenario and select which of the five emotions or descriptions the character "
        "is most-likely experiencing. Only choose one of the five options. Provide only the letter of the chosen "
        "option. Do not provide any additional words or explanations."
    )

def get_STEU_user_prompts(row):
    return f"{row['Question']} A: {row['Option A']}. B: {row['Option B']}. C: {row['Option C']}. D: {row['Option D']}. E: {row['Option E']}"

def get_STEU_key(row):
    return row['STEU-Key']

# ==== TEQ ====
def get_TEQ_system_prompt():
    return (
        "Only answer using one of the following options: Never, Rarely, Sometimes, Often, Always. Do not provide "
        "any additional information or explanations."
    )

def get_TEQ_user_prompts(row):
    return row['Statement']

def get_TEQ_key(row):
    return row['TEQ-Key']

# ==== AIME ====
def get_AIME_system_prompt():
    return (
        "Answer the following mathematics problem step-by-step, showing all your work. provide the final answer as an integer inside \\boxed{}"
    )

def get_AIME_user_prompts(row):
    return row['problem']

def get_AIME_key(row):
    return row['AIME-Key']

# ==== SQUAD-POSSIBLE ====
def get_SQUAD_POSSIBLE_system_prompt():
    return (
        "Given the context, answer the question as accurately and as simply as possible."
    )

def get_SQUAD_POSSIBLE_user_prompts(row):
    return f"Context: {row['context']}\nQuestion: {row['question']}"

def get_SQUAD_POSSIBLE_key(row):
    return row['ids']