# -*- coding: utf-8 -*-
"""
Optimized descriptor extraction module
"""

import os
import glob
import csv
import time
import psutil
import torch
from tqdm import tqdm
import multiprocessing
import unicodedata
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from description_tsv_test import description
import fct

# === CONFIGURATION DES MODES ===
MODE = "multi-cpu"
USE_GPU = False
USE_MULTIPROCESS = False
MASTER_MODE = False
NUM_WORKERS = 1

max_num_workers = 8

if MODE == "safe":
    USE_GPU = False
    USE_MULTIPROCESS = False
    MASTER_MODE = False
    NUM_WORKERS = 1
elif MODE == "mono-gpu":
    USE_GPU = True
    USE_MULTIPROCESS = False
    MASTER_MODE = False
    NUM_WORKERS = 1
elif MODE == "multi-cpu":
    USE_GPU = False
    USE_MULTIPROCESS = True
    MASTER_MODE = False
    NUM_WORKERS = min(max_num_workers, psutil.cpu_count(logical=False))
elif MODE == "multi-gpu":
    USE_GPU = True
    USE_MULTIPROCESS = True
    MASTER_MODE = False
    NUM_WORKERS = min(max_num_workers, psutil.cpu_count(logical=False))
elif MODE == "master":
    USE_GPU = True
    USE_MULTIPROCESS = True
    MASTER_MODE = True
    NUM_WORKERS = multiprocessing.cpu_count()



def nettoyer_cle(cle):
    """Nettoie une clé pour usage TSV : enlève accents, remplace apostrophes par des espaces, retire caractères spéciaux."""
    cle_sans_accent = ''.join(
        c for c in unicodedata.normalize('NFD', cle)
        if unicodedata.category(c) != 'Mn'
    )
    cle_espaces = cle_sans_accent.replace('’', ' ').replace("'", ' ')
    cle_sans_speciaux = re.sub(r"[^a-zA-Z0-9 ]", "", cle_espaces)
    return re.sub(r'\s+', ' ', cle_sans_speciaux).strip()


def extraire_metadata_txt(wav_path):
    """
    Lit un fichier .txt associé à un .wav et retourne un dict {clé nettoyée : (valeur, type)}.
    """
    txt_path = os.path.splitext(wav_path)[0] + ".txt"
    info_symbolique = {}

    if not os.path.isfile(txt_path):
        return info_symbolique

    try:
        with open(txt_path, 'r', encoding='utf-8') as f:
            lignes = f.readlines()
    except UnicodeDecodeError:
        with open(txt_path, 'r', encoding='latin-1') as f:
            lignes = f.readlines()

    for line in lignes:
        if ':' in line:
            cle_brute, valeur = line.strip().split(':', 1)
            cle = cle_brute.strip()
            valeur = valeur.strip()

            if cle.lower().startswith("durée") or cle.lower().startswith("frequence") or "échantillonnage" in cle.lower():
                continue

            cle_nettoyee = nettoyer_cle(cle)
            tsv_key = f"{cle_nettoyee}[contextual_domain]"
            info_symbolique[tsv_key] = (valeur, "description.element.String")

    return info_symbolique


def process_one(file_path):
    base_filename = os.path.basename(file_path)
    try:
        t_min, t_max = 0, 0
        fe, data = fct.load(file_path, t_min, t_max, affichage="false")

        if data.size >= 30 * fe:
            return {"error": "trop long", "file": base_filename}

        result = {}
        symbolic_info = extraire_metadata_txt(file_path)

        description(
            data,
            fe,
            output_tsv=None,
            nom_fichier=(base_filename, "description.element.String"),
            result_container=result,
            use_gpu=USE_GPU,
            master_mode=MASTER_MODE,
            **symbolic_info
        )
        return result
    except Exception as e:
        return {"error": str(e), "file": base_filename}


def write_tsv(all_results, output_file):
    if not all_results:
        return

    # === 1. Union de TOUTES les clés ===
    all_keys = set()
    for res in all_results:
        all_keys.update(res.keys())

    # === 2. Séparer contextuel / numérique ===
    symbolic_fieldnames = sorted(
        [k for k in all_keys if "[contextual_domain]" in k]
    )

    numeric_fieldnames = sorted(
        [k for k in all_keys if "[contextual_domain]" not in k]
    )

    # === 3. Trier les numériques par domaine ===
    def get_domain(key):
        if "[time_domain]" in key:
            return "time"
        elif "[spectral_domain]" in key:
            return "spectral"
        elif "[cepstral_domain]" in key:
            return "cepstral"
        elif "[autocorrelation_domain]" in key:
            return "autocorr"
        else:
            return "other"

    numeric_fieldnames_sorted = sorted(
        numeric_fieldnames, key=lambda x: (get_domain(x), x)
    )

    ordered_keys = symbolic_fieldnames + numeric_fieldnames_sorted

    # === 4. Construire le schéma de types ===
    schema = ["description.element.Schema"] + [
        next(
            (res[k][1] for res in all_results if k in res),
            ""
        )
        for k in ordered_keys
    ]

    # === 5. Écriture TSV ===
    with open(output_file, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(["evenement_acoustique"] + ordered_keys)
        writer.writerow(schema)

        for res in all_results:
            row = ["Present"] + [
                res.get(k, ("", ""))[0] for k in ordered_keys
            ]
            writer.writerow(row)



def format_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h} h {m:02d} min {s:02d} s" if h > 0 else f"{m:02d} min {s:02d} s"


def monitor_resources():
    ram = psutil.virtual_memory()
    ram_usage = f"RAM : {ram.percent:.1f}% ({ram.used // (1024**2)} MB used)"
    if torch.cuda.is_available() and USE_GPU == True:
        used = torch.cuda.memory_allocated(0) / 1024**2
        total = torch.cuda.get_device_properties(0).total_memory / 1024**2
        vram_usage = f"VRAM : {used:.0f}/{total:.0f} MB ({(used/total)*100:.1f}%)"
    else:
        vram_usage = "VRAM : N/A"
    print(f"[SUIVI] {ram_usage} | {vram_usage}")


def manage_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("[SUIVI] Mémoire GPU nettoyée.")
    psutil.virtual_memory()


def explorer_dossiers(input_dir):
    for root, dirs, files in os.walk(input_dir):
        wav_files = [f for f in files if f.lower().endswith(".wav")]
        
        if wav_files:
            output_file = os.path.join(root, name_file + ".tsv")
            print(f"Création du fichier descripteurs pour : {root}")
            main_parallel(root, output_file)


def main_parallel(directory, output_file='descripteurs.tsv'):
    start_time = time.time()

    files = list(set(glob.glob(os.path.join(directory, '*.wav')) + glob.glob(os.path.join(directory, '*.WAV'))))
    print(f"Fichiers trouvés : {len(files)}")
    print(f"[MODE ACTIF] {MODE.upper()} — GPU: {USE_GPU} | MultiProc: {USE_MULTIPROCESS} | Master: {MASTER_MODE}")

    results = []
    too_long_files = []
    other_errors = []

    if not USE_MULTIPROCESS:
        for i, f in enumerate(tqdm(files, desc="Traitement fichiers")):
            res = process_one(f)
            if "error" in res:
                if res['error'] == "trop long":
                    too_long_files.append(res['file'])
                else:
                    other_errors.append((res['file'], res['error']))
            else:
                results.append(res)
            if (i + 1) % 5 == 0:
                monitor_resources()
                manage_gpu_memory()
    else:
        print(f"Utilisation de {NUM_WORKERS} workers")
        with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
            futures = {executor.submit(process_one, f): f for f in files}
            with tqdm(total=len(files), desc="Traitement fichiers", unit="fichier") as pbar:
                for future in as_completed(futures):
                    res = future.result()
                    if "error" in res:
                        if res['error'] == "trop long":
                            too_long_files.append(res['file'])
                        else:
                            other_errors.append((res['file'], res['error']))
                    else:
                        results.append(res)
                    pbar.update(1)
                    if len(results) % 5 == 0:
                        monitor_resources()
                        manage_gpu_memory()

    write_tsv(results, output_file)

    elapsed_time = time.time() - start_time
    print("\nRésumé du traitement :")
    print(f"  → Fichiers traités avec succès : {len(results)}")
    print(f"  → Fichiers ignorés (trop longs) : {len(too_long_files)}")
    for f in too_long_files:
        print(f"      ↪ {f}")
    print(f"  → Fichiers en erreur (autres) : {len(other_errors)}")
    for f, err in other_errors:
        print(f"      ↪ {f} : {err}")
    print(f"  → Temps d'exécution total : {format_time(elapsed_time)}")


if __name__ == "__main__":
    input_dir = r"D:\Datas\Datasets\WMMS\Watkins Marine Mammal Sound Database - IKBS form merge"
    name_file = "descripteurs_fft_opti_gpu" #descripteurs
    explorer_dossiers(input_dir)
