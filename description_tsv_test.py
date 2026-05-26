# -*- coding: utf-8 -*-
"""
Optimized descriptor extraction module with GPU-aware and progress tracking.
Created on Mon Apr 14 15:26:47 2025
@author: cypri
"""

import os
import csv
import numpy as np
import fct
from tqdm import tqdm
import GPU_acc as gp
from scipy.signal import find_peaks, stft
from scipy.stats import skew, kurtosis, entropy

# === DESCRIPTOR DOMAIN LABELS ===
DOMAIN_LABELS = {
    "time": "time_domain",
    "spectral": "spectral_domain",
    "cepstral": "cepstral_domain",
    "autocorr": "autocorrelation_domain",
    "context": "contextual_domain"
}

# === DOMAINES DE TRANSFORMATION ===
def extract_domains(data, sample_rate, use_gpu=False, master_mode=False):
    """
    Extrait les différents domaines d'un signal (temporel, fréquentiel, cepstral, autocorrélation).
    :param data: Signal audio
    :param sample_rate: Fréquence d'échantillonnage du signal
    :param use_gpu: Si True, utilise le GPU pour les calculs
    :param master_mode: Si True, utilise toute la puissance du GPU
    :return: Dictionnaire contenant les différents domaines du signal
    """
    temporel = data

    # Calcul en mode GPU ou CPU
    if use_gpu:
        frequentiel = gp.fft(data, use_gpu=use_gpu, master_mode=master_mode)
        magnitude_spectrum = np.abs(frequentiel)
        log_spectrum = np.log(magnitude_spectrum + 1e-10)  # Ajout de 1e-10 pour éviter log(0)
        cepstral = gp.ifft(log_spectrum, use_gpu=use_gpu, master_mode=master_mode).real
        autocorr = gp.autocorrelate(data, use_gpu=use_gpu, master_mode=master_mode)
    else:
        frequentiel = np.fft.fft(data)
        magnitude_spectrum = np.abs(frequentiel)
        log_spectrum = np.log(magnitude_spectrum + 1e-10)  # Ajout de 1e-10 pour éviter log(0)
        cepstral = np.real(np.fft.ifft(log_spectrum))
        autocorr = np.correlate(data, data, mode='full')[len(data) - 1:]

    # Calcul du spectrogramme
    f, t, Zxx = fct.spec_adaptive_auto(data, sample_rate)
    #f, t, Zxx = stft(data, sample_rate)
    spectral = (f, t, Zxx)

    return {
        "temporel": temporel,
        "frequentiel": frequentiel,
        "magnitude": magnitude_spectrum,
        "log_spectrum": log_spectrum,
        "cepstral": cepstral,
        "spectral": spectral,
        "autocorrelation": autocorr
    }

# === STATS GÉNÉRIQUES ===
def domain_statistics(domain_name, array, domain_label):
    """
    Calcule des statistiques génériques (moyenne, médiane, écart-type, etc.) pour un domaine donné.
    :param name: Nom du domaine (temporel, fréquentiel, etc.)
    :param array: Données du domaine
    :return: Dictionnaire avec les statistiques calculées
    """
    return {
        f"{domain_name}Mean[{domain_label}]": (np.mean(array), "description.element.NumericAttribute"),
        f"{domain_name}Median[{domain_label}]": (np.median(array), "description.element.NumericAttribute"),
        f"{domain_name}Std[{domain_label}]": (np.std(array), "description.element.NumericAttribute"),
        f"{domain_name}Percentile25[{domain_label}]": (np.percentile(array, 25), "description.element.NumericAttribute"),
        f"{domain_name}Percentile75[{domain_label}]": (np.percentile(array, 75), "description.element.NumericAttribute"),
        f"{domain_name}Skewness[{domain_label}]": (skew(array), "description.element.NumericAttribute"),
        f"{domain_name}Kurtosis[{domain_label}]": (kurtosis(array), "description.element.NumericAttribute"),
    }


# === DESCRIPTEURS ===

def zero_crossing_rate(signal):
    """Calcul du Zero Crossing Rate (ZCR)."""
    return ((signal[:-1] * signal[1:]) < 0).sum() / len(signal)

def rms(signal):
    """Calcul du RMS (Root Mean Square)."""
    return np.sqrt(np.mean(signal**2))

def duration(signal, sample_rate):
    """Calcul de la durée du signal en secondes."""
    return len(signal) / sample_rate

def attack_time(signal, sample_rate):
    """Calcul du temps d'attaque (premier pic dépassant 60% de l'amplitude)."""
    peaks, _ = find_peaks(signal, height=np.max(signal) * 0.6)
    return peaks[0] / sample_rate if len(peaks) > 0 else 0

def spectral_centroid(signal, sample_rate):
    """Calcul du centroïde spectral (centre de masse du spectre)."""
    magnitudes = np.abs(np.fft.rfft(signal))
    freqs = np.linspace(0, sample_rate / 2, len(magnitudes))
    return np.sum(freqs * magnitudes) / np.sum(magnitudes)

def spectral_flatness(signal):
    """Calcul de la flatness spectrale (tonalité vs bruit)."""
    magnitudes = np.abs(np.fft.rfft(signal))
    geometric = np.exp(np.mean(np.log(magnitudes + 1e-10)))  # Protection contre log(0)
    arithmetic = np.mean(magnitudes)
    return geometric / arithmetic

def spectral_rolloff(signal, sample_rate, roll_percent=0.85):
    """Calcul du spectral rolloff (fréquence de coupure à un certain pourcentage d'énergie)."""
    magnitudes = np.abs(np.fft.rfft(signal))
    cumulative = np.cumsum(magnitudes)
    threshold = roll_percent * np.sum(magnitudes)
    idx = np.where(cumulative >= threshold)[0][0]
    return idx / len(magnitudes) * (sample_rate / 2)

def spectral_flux(spectrum):
    """Calcul du spectral flux (changement entre trames spectrales successives)."""
    flux = np.sqrt(np.sum(np.diff(np.abs(spectrum))**2))
    return flux

def f0_autocorr(autocorr, sample_rate):
    """Estimation de la fréquence fondamentale à partir de l'autocorrélation."""
    peaks, _ = find_peaks(autocorr)
    if len(peaks) > 1:
        return sample_rate / peaks[1]
    return 0

def spectral_skewness_kurtosis(spectrum):
    """Calcul de l'asymétrie et de la kurtose du spectre."""
    return skew(spectrum), kurtosis(spectrum)

def spectral_entropy(spectrum):
    """Calcul de l'entropie spectrale (répartition de l'énergie)."""
    norm_spec = spectrum / np.sum(spectrum + 1e-10)
    return entropy(norm_spec)

def jitter(signal):
    """Calcul du jitter (variation des périodes)."""
    diffs = np.abs(np.diff(signal))
    return np.std(diffs) / (np.mean(diffs) + 1e-10)

def shimmer(signal):
    """Calcul du shimmer (variation des amplitudes)."""
    return np.mean(np.abs(np.diff(signal)))

def harmonic_to_noise_ratio(autocorr):
    """
    Calcul du rapport Harmonicité / Bruit (HNR) basé sur l'autocorrélation.
    Evite les erreurs dans log10 si les valeurs sont faibles ou nulles.
    """
    signal_power = np.max(autocorr)
    noise_power = np.mean(autocorr)

    # Ajouter un contrôle pour éviter log10 sur des valeurs nulles ou négatives
    if signal_power <= 0 or noise_power <= 0:
        return 0.0  # Retourne 0 si les valeurs sont invalides

    return 10 * np.log10((signal_power + 1e-10) / (noise_power + 1e-10))

def spectral_spread(spectrum):
    """Calcul de l'étendue spectrale (dispersion autour de la moyenne)."""
    mean = np.mean(spectrum)
    return np.sqrt(np.mean((spectrum - mean) ** 2))

def spectral_tilt(spectrum):
    """Calcul de l'inclinaison spectrale (pente log-log)."""
    freqs = np.linspace(1, len(spectrum), len(spectrum))
    slope = np.polyfit(np.log(freqs), 20 * np.log10(spectrum + 1e-10), 1)[0]
    return slope

def spectral_crest(spectrum):
    """Calcul du spectral crest (pic max / moyenne du spectre)."""
    return np.max(spectrum) / (np.mean(spectrum) + 1e-10)

def time_centroid(signal, sample_rate):
    """Calcul du centroïde temporel (centre de masse pondéré par l'énergie)."""
    times = np.arange(len(signal)) / sample_rate
    energy = signal ** 2
    return np.sum(times * energy) / (np.sum(energy) + 1e-10)

def spectral_balance(spectrum):
    """Calcul de l'équilibre spectral (basse fréquence / haute fréquence)."""
    midpoint = len(spectrum) // 2
    low_energy = np.sum(spectrum[:midpoint])
    high_energy = np.sum(spectrum[midpoint:])
    return (low_energy - high_energy) / (low_energy + high_energy + 1e-10)

def harmonic_deviation(spectrum):
    """Calcul de la déviation harmonique (écart entre les pics harmoniques)."""
    harmonics = spectrum[::int(len(spectrum)/10)]
    return np.std(np.diff(harmonics))

def spectral_centroid_deviation(spectrum):
    """Calcul de la déviation du centroïde spectral (écart à la moyenne)."""
    centroid = np.mean(spectrum)
    return np.mean(np.abs(spectrum - centroid))

# # === MFSC avec GPU DCT si activé ===
# def mfsc(signal, sample_rate, n_coeffs=13, use_gpu=False, master_mode=False):
#     """Calcul des MFSC (coefficients spectro-temporels) avec DCT (Discrete Cosine Transform) en mode GPU si activé."""
#     spectrum = np.abs(np.fft.fft(signal))[:len(signal)//2]
#     coeffs = gp.dct(spectrum, type=2, norm='ortho', use_gpu=use_gpu, master_mode=master_mode)[:n_coeffs]
#     return coeffs


# === CALCUL PRINCIPAL ===
def description(data, sample_rate, output_tsv='descriptors.tsv',
                result_container=None, use_gpu=False, master_mode=False, **additional_info):

    domains = extract_domains(data, sample_rate, use_gpu=use_gpu, master_mode=master_mode)
    descriptors = {}

    all_descriptor_keys = [
        'Duration', 'RMS', 'ZCR', 'AttackTime', 'Jitter', 'Shimmer', 'TimeCentroid',
        'SpectralFlux', 'SpectralDecrease', 'SpectralEntropy', 'SpectralSpread',
        'SpectralTilt', 'SpectralCrest', 'SpectralBalance',
        'SpectralCentroidDeviation', 'HarmonicDeviation',
        'SpectralSkewness', 'SpectralKurtosis',
        'CepstrumMax', 'CepstrumMin', 'CepstralPeakProminence',
        'CepstralDeviation', 'FundamentalFrequency', 'HarmonicToNoiseRatio'
    ]

    TOTAL_DESCRIPTORS = len(all_descriptor_keys) + (7 + 7 + 7)# + 13

    filename = additional_info.get(
        f"file_name[{DOMAIN_LABELS['context']}]",
        ("Inconnu",)
    )[0]

    with tqdm(total=TOTAL_DESCRIPTORS, desc=f"{filename} - Calcul", leave=False,
              bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed} < {remaining}, {rate_fmt}]") as pbar:

        # === TIME DOMAIN ===
        for name, func in [
            ('Duration', lambda: duration(domains['temporel'], sample_rate)),
            ('RMS', lambda: rms(domains['temporel'])),
            ('ZCR', lambda: zero_crossing_rate(domains['temporel'])),
            ('AttackTime', lambda: attack_time(domains['temporel'], sample_rate)),
            ('Jitter', lambda: jitter(domains['temporel'])),
            ('Shimmer', lambda: shimmer(domains['temporel'])),
            ('TimeCentroid', lambda: time_centroid(domains['temporel'], sample_rate))
        ]:
            descriptors[f"{name}[{DOMAIN_LABELS['time']}]"] = (
                func(), "description.element.NumericAttribute"
            )
            pbar.update(1)

        for key, value in domain_statistics(
            "Time", domains['temporel'], DOMAIN_LABELS['time']
        ).items():
            descriptors[key] = value
            pbar.update(1)

        # === SPECTRAL DOMAIN ===
        spectrum = domains['magnitude']

        for name, func in [
            ('SpectralFlux', lambda: spectral_flux(spectrum)),
            ('SpectralDecrease', lambda: np.mean(np.diff(spectrum))),
            ('SpectralEntropy', lambda: spectral_entropy(spectrum)),
            ('SpectralSpread', lambda: spectral_spread(spectrum)),
            ('SpectralTilt', lambda: spectral_tilt(spectrum)),
            ('SpectralCrest', lambda: spectral_crest(spectrum)),
            ('SpectralBalance', lambda: spectral_balance(spectrum)),
            ('SpectralCentroidDeviation', lambda: spectral_centroid_deviation(spectrum)),
            ('HarmonicDeviation', lambda: harmonic_deviation(spectrum))
        ]:
            descriptors[f"{name}[{DOMAIN_LABELS['spectral']}]"] = (
                func(), "description.element.NumericAttribute"
            )
            pbar.update(1)

        skew_val, kurt_val = spectral_skewness_kurtosis(spectrum)
        descriptors[f"SpectralSkewness[{DOMAIN_LABELS['spectral']}]"] = (
            skew_val, "description.element.NumericAttribute"
        )
        pbar.update(1)

        descriptors[f"SpectralKurtosis[{DOMAIN_LABELS['spectral']}]"] = (
            kurt_val, "description.element.NumericAttribute"
        )
        pbar.update(1)

        for key, value in domain_statistics(
            "Spectral", spectrum, DOMAIN_LABELS['spectral']
        ).items():
            descriptors[key] = value
            pbar.update(1)

        # === CEPSTRAL DOMAIN ===
        cep = domains['cepstral']

        for name, value in {
            'CepstrumMax': np.max(cep),
            'CepstrumMin': np.min(cep),
            'CepstralPeakProminence': np.max(cep) - np.mean(cep),
            'CepstralDeviation': np.std(cep)
        }.items():
            descriptors[f"{name}[{DOMAIN_LABELS['cepstral']}]"] = (
                value, "description.element.NumericAttribute"
            )
            pbar.update(1)

        for key, value in domain_statistics(
            "Cepstral", cep, DOMAIN_LABELS['cepstral']
        ).items():
            descriptors[key] = value
            pbar.update(1)

        # # === MFSC (CEPSTRAL) ===
        # mfsc_coeffs = mfsc(
        #     domains['temporel'], sample_rate,
        #     use_gpu=use_gpu, master_mode=master_mode
        # )

        # for i, val in enumerate(mfsc_coeffs):
        #     descriptors[f"MFSC_Coeff_{i+1}[{DOMAIN_LABELS['cepstral']}]"] = (
        #         val, "description.element.NumericAttribute"
        #     )
        #     pbar.update(1)

        # === AUTOCORRELATION DOMAIN ===
        autocorr = domains['autocorrelation']

        descriptors[f"FundamentalFrequency[{DOMAIN_LABELS['autocorr']}]"] = (
            f0_autocorr(autocorr, sample_rate),
            "description.element.NumericAttribute"
        )
        pbar.update(1)

        descriptors[f"HarmonicToNoiseRatio[{DOMAIN_LABELS['autocorr']}]"] = (
            harmonic_to_noise_ratio(autocorr),
            "description.element.NumericAttribute"
        )
        pbar.update(1)

    # === CONTEXTUAL METADATA ===
    for key, (value, dtype) in additional_info.items():
        descriptors[key] = (value, dtype)

    if result_container is not None:
        result_container.update(descriptors)
        return

    header_row1 = ["evenement_acoustique"] + list(descriptors.keys())
    header_row2 = ["description.element.Schema"] + [dtype for _, dtype in descriptors.values()]
    file_exists = os.path.isfile(output_tsv)

    with open(output_tsv, 'a' if file_exists else 'w', newline='') as file:
        writer = csv.writer(file, delimiter='\t')
        if not file_exists:
            writer.writerow(header_row1)
            writer.writerow(header_row2)
        row = ["Present"] + [value for value, _ in descriptors.values()]
        writer.writerow(row)