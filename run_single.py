import os
import subprocess
import sys
import random
from datetime import datetime
import itertools
from typing import Optional, Tuple

import hashlib, json
def hash_layers(layers: list[int]) -> str:
    canonical = json.dumps(sorted(layers))
    return hashlib.sha256(canonical.encode()).hexdigest()[:8]

# ==== User Parameters ====
MODELS: str = ["Llama3.2-1B-Instruct"]
PROMPTS: str = ["Only answer using one of the following options: Strongly Disagree, Disagree, Neutral, Agree, Strongly Agree. Do not provide any additional information or explanations. Question: It is hard for me to see someone suffering."]
TEMPERATURES: float = [0.0]
TOP_PS: float = [0.9]
NUM_TRIALS: int = 1
IMPAIRMENTS: int = [5]
IMPAIRMENT_DEGREES: float = [1.0]
# IMPAIRMENT_LAYERS: list[int] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
IMPAIRMENT_LAYERS: list[int] = []

# ==== Fixed Parameters ====
MAX_SEQ_LEN: int = 2048
MAX_BATCH_SIZE: int = 1
NGPUS: int = 1

# ==== Determined Parameters ====
SEED: int
DATE: str
TIME: str
RESPONSE_FOLDER: str
QUESTIONS_CSV_PATH: str
OUTPUT_CSV_PATH: str
CHECKPOINT_DIR: str
TRIAL: int

LAYERS_HASH = hash_layers(IMPAIRMENT_LAYERS)

# ==== Repo Root ====
repo_root = subprocess.check_output(
    ["git", "rev-parse", "--show-toplevel"], text=True
).strip()

# ==== Running =====
start_time = datetime.now()

for MODEL in MODELS:
    for PROMPT in PROMPTS:
        for TEMPERATURE in TEMPERATURES:
            for TOP_P in TOP_PS:
                for IMPAIRMENT in IMPAIRMENTS:
                    for IMPAIRMENT_DEGREE in IMPAIRMENT_DEGREES:
                        TRIAL = 0

                        for num_trial in range(NUM_TRIALS):
                            SEED = num_trial
                            DATE = datetime.now().strftime("%Y-%m-%d")
                            TIME = datetime.now().strftime("%H:%M:%S")

                            CHECKPOINT_DIR = os.path.expanduser(f"~/.llama/checkpoints/{MODEL}")
                            # =========================

                            # Prepare environment
                            env = os.environ.copy()
                            env["PYTHONPATH"] = repo_root

                            # Base torchrun command
                            cmd = [
                                "torchrun",
                                f"--nproc_per_node={NGPUS}",
                                "-m",
                                f"tests.scripts.Single_Prompter",
                                CHECKPOINT_DIR,
                                "--world_size", str(NGPUS),
                            ]

                            # Add your parameters automatically
                            param_map = {
                                "--model": MODEL,
                                "--prompt": PROMPT,
                                "--temperature": TEMPERATURE,
                                "--top_p": TOP_P,
                                "--max_seq_len": MAX_SEQ_LEN,
                                "--max_batch_size": MAX_BATCH_SIZE,
                                "--seed": SEED,
                                "--trial": TRIAL,
                                "--impairment": IMPAIRMENT,
                                "--impairment_degree": IMPAIRMENT_DEGREE,
                                "--impairment_layers": IMPAIRMENT_LAYERS,
                                "--layers_hash": LAYERS_HASH,
                                "--date": DATE,
                                "--time": TIME,
                            }

                            for k, v in param_map.items():
                                if isinstance(v, list):
                                    # Convert [1, 2, 3] -> "[1,2,3]" so Fire parses it cleanly
                                    stringified_list = str(v).replace(" ", "")
                                    cmd.extend([k, stringified_list])
                                else:
                                    cmd.extend([k, str(v)])

                            # Append any extra CLI arguments passed to this wrapper
                            # Example: python run_d70.py --batch_size 16 --custom_flag True
                            cmd.extend(sys.argv[1:])

                            # Show and run
                            print("Running:", " ".join(cmd))
                            subprocess.run(cmd, env=env, check=True)
                            