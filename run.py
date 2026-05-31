import os
import subprocess
import sys
import random
from datetime import datetime
import itertools
import hashlib, json

# from constants import MODELS, DATASETS, TEMPERATURES, TOP_PS, NUM_TRIALS, IMPAIRMENTS, IMPAIRMENT_DEGREES, IMPAIRMENT_LAYERS, MAX_SEQ_LEN, MAX_BATCH_SIZE, NGPUS
from constants import EXPERIMENTS


def hash_layers(layers: list[int]) -> str:
    canonical = json.dumps(sorted(layers))
    return hashlib.sha256(canonical.encode()).hexdigest()[:8]

# ==== Determined Parameters ====
SEED: int
DATE: str
TIME: str
RESPONSE_FOLDER: str
QUESTIONS_CSV_PATH: str
OUTPUT_CSV_PATH: str
CHECKPOINT_DIR: str
TRIAL: int

# ==== Repo Root ====
repo_root = subprocess.check_output(
    ["git", "rev-parse", "--show-toplevel"], text=True
).strip()

for experiment in EXPERIMENTS:

    MODELS = experiment.MODELS
    DATASETS = experiment.DATASETS
    TEMPERATURES = experiment.TEMPERATURES
    TOP_PS = experiment.TOP_PS
    NUM_TRIALS = experiment.NUM_TRIALS
    IMPAIRMENTS = experiment.IMPAIRMENTS
    IMPAIRMENT_DEGREES = experiment.IMPAIRMENT_DEGREES
    IMPAIRMENT_LAYERS = experiment.IMPAIRMENT_LAYERS
    MAX_SEQ_LEN = experiment.MAX_SEQ_LEN
    MAX_BATCH_SIZE = experiment.MAX_BATCH_SIZE
    LAYERS_HASH = hash_layers(IMPAIRMENT_LAYERS) 

    # ==== Running =====
    start_time = datetime.now()
    with open("logs.txt", "a") as log_file:
        log_file.write(f"========================================\n")
        log_file.write(f"========================================\n")
        log_file.write(f"Run started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\t Models: {', '.join(MODELS)}\n\t Datasets: {', '.join(DATASETS)}\n\t Temperatures: {', '.join(map(str, TEMPERATURES))}\n\t Top Ps: {', '.join(map(str, TOP_PS))}\n\t Impairments: {', '.join(map(str, IMPAIRMENTS))}\n\t Impairment Degrees: {', '.join(map(str, IMPAIRMENT_DEGREES))}\n\t Impairment Layers: {', '.join(map(str, IMPAIRMENT_LAYERS))} (Hash: {LAYERS_HASH})\n\t Trials: {NUM_TRIALS}\n")
        log_file.write(f"========================================\n")

    for MODEL in MODELS:
        for DATASET in DATASETS:
            for TEMPERATURE in TEMPERATURES:
                for TOP_P in TOP_PS:
                    for IMPAIRMENT in IMPAIRMENTS:
                        for IMPAIRMENT_DEGREE in IMPAIRMENT_DEGREES:
                            TRIAL = 0

                            for num_trial in range(NUM_TRIALS):
                                DATE = datetime.now().strftime("%Y-%m-%d")
                                TIME = datetime.now().strftime("%H:%M:%S")

                                RESPONSE_FOLDER = f"{repo_root}/tests/responses/{DATASET}/layerwiswe/{MODEL}/impairment-{IMPAIRMENT}/degree-{IMPAIRMENT_DEGREE}"
                                if not os.path.exists(RESPONSE_FOLDER):
                                    os.makedirs(RESPONSE_FOLDER, exist_ok=True)

                                QUESTIONS_CSV_PATH = f"{repo_root}/tests/datasets/{DATASET}.csv"

                                # Find the next available OUTPUT_CSV_PATH without overwriting existing files
                                for trial in itertools.count(TRIAL):
                                    OUTPUT_CSV_PATH = (
                                        f"{RESPONSE_FOLDER}/{DATASET}_responses_{MODEL}_impairment_{IMPAIRMENT}_degree_{IMPAIRMENT_DEGREE}_layer_{hash_layers(IMPAIRMENT_LAYERS)}_temp_{TEMPERATURE}_top_p_{TOP_P}_trial_{trial}.csv"
                                    )
                                    if not os.path.exists(OUTPUT_CSV_PATH):
                                        TRIAL = trial  # Update TRIAL to the found value
                                        break
                                # =========================
                                
                                SEED = trial
                                # SEED=0
                                CHECKPOINT_DIR = os.path.expanduser(f"~/.llama/checkpoints/{MODEL}")
                                # =========================

                                # Prepare environment
                                env = os.environ.copy()
                                env["PYTHONPATH"] = repo_root

                                # Base torchrun command
                                cmd = [
                                    "torchrun",
                                    f"--nproc_per_node={experiment.NGPUS}",
                                    "-m",
                                    f"tests.scripts.Prompter",
                                    CHECKPOINT_DIR,
                                    "--world_size", str(experiment.NGPUS),
                                ]

                                # Add your parameters automatically
                                param_map = {
                                    "--model": MODEL,
                                    "--dataset": DATASET,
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
                                    "--questions_csv_path": QUESTIONS_CSV_PATH,
                                    "--output_csv_path": OUTPUT_CSV_PATH,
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

                                with open("logs.txt", "a") as log_file:
                                    log_file.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}: Started - Model: {MODEL}, Dataset: {DATASET}, Temperature: {TEMPERATURE}, Top P: {TOP_P}, Impairment: {IMPAIRMENT}, Impairment Degree: {IMPAIRMENT_DEGREE}, Impairment Layers: {IMPAIRMENT_LAYERS} (Hash: {LAYERS_HASH}), Trial: {TRIAL}\n")


                                # Show and run
                                print("Running:", " ".join(cmd))
                                subprocess.run(cmd, env=env, check=True)
                                with open("logs.txt", "a") as log_file:
                                    log_file.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}: Completed - Model: {MODEL}, Dataset: {DATASET}, Temperature: {TEMPERATURE}, Top P: {TOP_P}, Impairment: {IMPAIRMENT}, Impairment Degree: {IMPAIRMENT_DEGREE}, Impairment Layers: {IMPAIRMENT_LAYERS} (Hash: {LAYERS_HASH}), Trial: {TRIAL}\n")

    end_time = datetime.now()
    with open("logs.txt", "a") as log_file:
        log_file.write(f"========================================\n")
        log_file.write(f"Run ended at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n \t Models: {', '.join(MODELS)}\n\t Datasets: {', '.join(DATASETS)}\n\t Temperatures: {', '.join(map(str, TEMPERATURES))}\n\t Top Ps: {', '.join(map(str, TOP_PS))}\n\t Impairments: {', '.join(map(str, IMPAIRMENTS))}\n\t Impairment Degrees: {', '.join(map(str, IMPAIRMENT_DEGREES))}\n\t Impairment Layers: {', '.join(map(str, IMPAIRMENT_LAYERS))} (Hash: {LAYERS_HASH})\n\t Trials: {NUM_TRIALS}\n")
        log_file.write(f"========================================\n")
        log_file.write(f"Run time: {end_time - start_time}\n")
        log_file.close()