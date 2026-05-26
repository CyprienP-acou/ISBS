# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
import scipy as sc
from scipy.signal import stft, istft, correlate
import os
import pandas as pd
from scipy.signal import wiener
import warnings
from scipy.io.wavfile import WavFileWarning
from mne.time_frequency import tfr_array_multitaper
from ssqueezepy import ssq_cwt

""" Fonction de récupération des fichiers WAV dans un répertoire """

def get_wav_files(directory):
    """
    Recherche et retourne la liste des fichiers WAV dans le répertoire spécifié.

    Paramètres :
    directory : str
        Chemin du répertoire à explorer

    Sortie :
    list : Liste des chemins complets des fichiers WAV trouvés
    """
    wav_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.WAV') or file.endswith('.wav'):
                wav_files.append(os.path.join(root, file))
    return wav_files


""" Chargement du fichier audio avec option de réduction des données """

def load(filename, x_min, x_max, affichage, verif_gain = True):
    """
    Charge un fichier WAV et réduit le signal si nécessaire.

    Paramètres :
    filename : str
        Chemin du fichier audio
    x_min : float
        Limite inférieure du signal à conserver (en secondes)
    x_max : float
        Limite supérieure du signal à conserver (en secondes)
    affichage : str
        Si true, affiche les données brutes et vérifiées

    Sortie :
    tuple : (fe, data_verif)
        fe : Fréquence d'échantillonnage du signal
        data_verif : Signal audio vérifié après correction du gain
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WavFileWarning)
        fe, data_full = wavfile.read(filename)

    if x_min != 0 and x_max != 0:
        data_int = reduc_data(data_full, x_min, x_max, fe)
    else:
        data_int = data_full

    data_64 = data_int.astype(np.float64)/np.max(abs(data_int.astype(np.float64)))

    if len(data_64.shape) == 2:
        if np.all(data_64[:, 0] == data_64[:, 1]):
            data = data_64[:, 0]
    else:
        data = data_64

    if verif_gain == True:
        data_verif = var_gain(data, fe)
    else :
        data_verif = data

    if affichage == "true":
        plt.Figure()
        plot_data_brute(fe, data)
        plt.show()
        if data_verif is not data:
            plt.figure()
            plot_data_brute(fe, data_verif)
            plt.show()

    return fe, data_verif


""" Vérification et correction de la variation de gain dans un signal """

def var_gain(data, fe, duree_check=30.0, seuil_variation=0.1):
    
    """
    Vérifie la stabilité du gain dans les premières secondes de l'enregistrement.

    Paramètres :
    data : ndarray
        Signal audio (mono ou multi-voies)
    fe : int
        Fréquence d'échantillonnage
    duree_check : float
        Durée sur laquelle vérifier la stabilité du gain (en secondes)
    seuil_variation : float
        Seuil de variation toléré (en pourcentage)

    Sortie :
    ndarray : Signal corrigé avec la partie instable supprimée
    """   
    
    n_samples_check = int(duree_check * fe)
    
    if n_samples_check < data.shape[0]:
            
        
        if len(data.shape) == 1:
            # Signal mono
            return verifier_gain(data, fe, n_samples_check, seuil_variation)
        else:
            # Signal multi-voies, traiter chaque voie séparément
            data_stable = np.zeros_like(data)
            for voie in range(data.shape[1]):
                data_stable[:, voie] = verifier_gain(data[:, voie], fe, n_samples_check, seuil_variation)
            return data_stable
        
    else :
        return data


def verifier_gain(signal, fe, n_samples_check, seuil_variation):
    """
    Vérifie la stabilité du gain sur un signal mono.

    Paramètres :
    signal : ndarray
        Signal mono à vérifier
    fe : int
        Fréquence d'échantillonnage
    n_samples_check : int
        Nombre d'échantillons à vérifier au début
    seuil_variation : float
        Seuil de variation toléré (en pourcentage)

    Sortie :
    ndarray : Signal avec la partie instable supprimée
    """
    debut_signal = signal[:n_samples_check]
    taille_fenetre = int(fe * 0.1)  # Fenêtres de 0.1 seconde
    n_fenetres = n_samples_check // taille_fenetre

    # Calculer le RMS de chaque fenêtre
    rms_fenetres = np.array([np.sqrt(np.mean(debut_signal[i*taille_fenetre:(i+1)*taille_fenetre] ** 2)) for i in range(n_fenetres)])
    
    # Calculer la moyenne et l'écart-type des RMS
    moyenne_rms = np.mean(rms_fenetres)
    ecart_type_rms = np.std(rms_fenetres)

    stable_index = 0
    for i, rms in enumerate(rms_fenetres):
        if abs(rms - moyenne_rms) > seuil_variation * ecart_type_rms:
            stable_index = (i+1) * taille_fenetre
        else:
            break
    
    # Supprimer la partie instable (si stable_index > 0)
    if stable_index > 0:
        print(str(stable_index/fe) + " s de découpée")
        return signal[stable_index:]
    
    return signal



""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
""" Filtrage audio """

def filtre(data, fe, fc, affichage):
    """
    Applique un filtrage passe-haut et un filtrage impulsionnel.
    
    Paramètres :
    data : ndarray
        Signal audio (mono ou multi-voies)
    fe : int
        Fréquence d'échantillonnage
    fc : float
        Fréquence de coupure du filtre passe-haut
    affichage : bool
        Si True, affiche le signal filtré
    
    Sortie :
    ndarray : Signal filtré
    """
    
    if len(data.shape) == 1:
        mean_data, std_data, data = filtre_impuls(data)
        # data = filtre_passe_haut(data, fc, fe)
        # data = filtre_passe_bande(data, 1500, 2000, fe)

        
    else:
        nb_voies = data.shape[1]
        mean_data, std_data = np.linspace(0,nb_voies-1,nb_voies), np.linspace(0,nb_voies-1,nb_voies)
        for ii in range(nb_voies):
            mean_data[ii], std_data[ii], data[:,ii] = filtre_impuls(data[:,ii])
            # data[:,ii] = filtre_passe_haut(data[:,ii], fc, fe)
            # data[:,ii] = (data[:,ii]/np.max(abs(data[:,ii])))
            
    if affichage == "true":
        plot_data(fe,data,mean_data,std_data)
                   
        
    return data#, mean_data, std_data






def filtre_passe_haut(signal, fc, fs):
    
    """
    Applique un filtre passe-haut Butterworth au signal.
    
    Paramètres :
    signal : ndarray
        Signal audio
    fc : float
        Fréquence de coupure du filtre passe-haut
    fs : int
        Fréquence d'échantillonnage
    
    Sortie :
    ndarray : Signal filtré
    """
    
    # Paramètres du filtre Butterworth passe-haut
    order = 2  # Ordre du filtre
    cutoff = fc  # Fréquence de coupure en Hz

    # Conception du filtre Butterworth passe-haut
    b, a = sc.signal.butter(order, cutoff / (0.5 * fs), btype='high')

    # Visualiser la réponse en fréquence du filtre
    w, h = sc.signal.freqz(b, a, worN=8000)
    plt.figure(figsize=(12, 6))
    plt.plot(0.5 * fs * w / np.pi, 20 * np.log10(np.abs(h)), 'b')
    plt.axvline(cutoff, color='r', linestyle='--', label=f'Fréquence de coupure: {cutoff} Hz')
    plt.xlim(0, 0.5 * fs)
    plt.ylim(-100, 5)
    plt.xlabel('Fréquence [Hz]')
    plt.ylabel('Gain [dB]')
    plt.title('Réponse en fréquence du filtre Butterworth passe-haut')
    plt.grid()
    plt.legend()
    plt.show()

    # Application du filtre au signal
    filtered_signal = sc.signal.filtfilt(b, a, signal)

    return filtered_signal

def filtre_passe_bande(signal, fmin, fmax, fs):
    
    # Paramètres du filtre Butterworth passe-haut
    order = 1  # Ordre du filtre
    
    # Fréquences de coupure pour un filtre passe-bande
    low_cutoff = fmin
    high_cutoff = fmax
    
    b, a = sc.signal.butter(order, [low_cutoff / (0.5 * fs), high_cutoff / (0.5 * fs)], btype='bandstop')

    # # Visualiser la réponse en fréquence du filtre
    # w, h = sc.signal.freqz(b, a, worN=8000)
    # plt.figure(figsize=(12, 6))
    # plt.plot(0.5 * fs * w / np.pi, 20 * np.log10(np.abs(h)), 'b')
    # plt.axvline(cutoff, color='r', linestyle='--', label=f'Fréquence de coupure: {low_cutoff} {hight_cutoff} Hz')
    # plt.xlim(0, 0.5 * fs)
    # plt.ylim(-100, 5)
    # plt.xlabel('Fréquence [Hz]')
    # plt.ylabel('Gain [dB]')
    # plt.title('Réponse en fréquence du filtre Butterworth passe-haut')
    # plt.grid()
    # plt.legend()
    # plt.show()

    # Application du filtre au signal
    filtered_signal = sc.signal.filtfilt(b, a, signal)

    return filtered_signal
    
def filtre_impuls(data):
    
    """
   Filtre les impulsions du signal en remplaçant les valeurs anormales.

   Paramètres :
   data : ndarray
       Signal audio

   Sortie :
   tuple : (mean_data, std_data, data)
       mean_data : Moyenne du signal
       std_data : Écart-type du signal
       data : Signal filtré
   """
    mean_data = np.mean(data)
    std_data = np.std(data)
    data = np.where(abs(data)<10*std_data, data, mean_data+(std_data*((2*np.random.rand())-1)))
    return mean_data, std_data, data


""" Filtrage via fréquences """


def filtre_Wiener(data,fe):
    
    """
   Applique un filtre Wiener au signal audio.

   Paramètres :
   data : ndarray
       Signal audio
   fe : int
       Fréquence d'échantillonnage

   Sortie :
   ndarray : Signal filtré avec le filtre de Wiener
   """
   
    # Paramètres du filtre de Wiener
    window_size = 100  # Taille de la fenêtre de filtrage
    estimated_noise_variance = None  # Laisser à None pour estimer automatiquement à partir du signal
    
    # Application du filtre de Wiener avec les paramètres spécifiés
    denoised_signal = wiener(data, mysize=window_size, noise=estimated_noise_variance)

    
    # # Affichage du signal original et du signal débruité
    # time = np.arange(len(data)) / fe
    
    # plt.figure(figsize=(10, 6))
    # plt.subplot(2, 1, 1)
    # plt.plot(time, data)
    # plt.title('Signal Bruité')
    # plt.xlabel('Temps [s]')
    # plt.ylabel('Amplitude')
    
    # plt.subplot(2, 1, 2)
    # plt.plot(time, denoised_signal, color='red')
    # plt.title('Signal Débruité (Filtrage Wiener)')
    # plt.xlabel('Temps [s]')
    # plt.ylabel('Amplitude')
    
    # plt.tight_layout()
    # plt.show()
    
    return denoised_signal


def noise_reduction(Zxx, percentage=20):
    """
    Réalise un débruitage en soustrayant le spectre moyen des fenêtres à faible puissance.
    
    Paramètres :
    - Zxx : le spectre acoustique complexe obtenu via STFT (forme: [fréquences, temps])
    - percentage : pourcentage des fenêtres avec la plus faible puissance à considérer pour le bruit de fond
    
    Retourne :
    - Zxx_cleaned : le spectre débruité après soustraction du spectre moyen des fenêtres faibles.
    """
    # 1. Calcul de la puissance du signal dans chaque fenêtre temporelle
    power = np.abs(Zxx)**2  # Puissance pour chaque fenêtre [fréquences, temps]

    # 2. Moyenne de la puissance sur l'axe des fréquences (pour chaque fenêtre temporelle)
    power_per_window = np.mean(power, axis=0)  # Moyenne de puissance par fenêtre temporelle

    # 3. Trouver les indices des fenêtres avec les plus faibles puissances
    num_windows = Zxx.shape[1]
    num_low_power_windows = int(percentage / 100 * num_windows)

    # Trouver les indices des fenêtres avec les plus faibles puissances
    low_power_indices = np.argsort(power_per_window)[:num_low_power_windows]

    # 4. Calculer le spectre moyen des fenêtres de faible puissance
    low_power_spectra = Zxx[:, low_power_indices]
    mean_low_power_spectrum = np.mean(low_power_spectra, axis=1)
    
    # # Créer une série Pandas et calculer la moyenne glissante
    mean_series = pd.Series(dB_Spec(np.mean(Zxx, axis=1)))
    moving_average_mean_dB = mean_series.rolling(window=2 * 10).mean()
    
    # Créer une série Pandas et calculer la moyenne glissante
    low_power_series = pd.Series(dB_Spec(mean_low_power_spectrum))
    moving_average_dB = low_power_series.rolling(window=2 * 10, min_periods=1).mean()
    
    # plt.figure()
    # plt.subplot(3,1,1)
    # plt.plot(dB_Spec(np.mean(Zxx, axis=1)))
    # plt.plot(moving_average_mean_dB)
    # plt.subplot(3,1,2)
    # plt.plot(dB_Spec(mean_low_power_spectrum))
    # plt.plot(moving_average_dB)
    # plt.subplot(3,1,3)
    # plt.plot(moving_average_dB-moving_average_mean_dB)
    # plt.show

    
    moving_cleaned = un_dB_spec(moving_average_dB, mean_low_power_spectrum, np.min(abs(mean_low_power_spectrum)))


    # 5. Soustraction du spectre moyen des faibles puissances de tout le spectre (débruitage)
    Zxx_cleaned1 = Zxx - mean_low_power_spectrum[:, np.newaxis]
    
    Zxx_cleaned2 = Zxx - moving_cleaned.to_numpy()[:, np.newaxis]
    
    # plt.figure()
    # plt.subplot(2,1,1)
    # plt.plot(mean_low_power_spectrum[:, np.newaxis])
    # plt.subplot(2,1,2)
    # plt.plot(moving_cleaned.to_numpy()[:, np.newaxis])

    return Zxx_cleaned1, Zxx_cleaned2


def motor_noise_filter(data, fe, cepstre_threshold=0.1, corr_threshold=0.1, freq_min=1000, freq_max=10000):
    """
    Détecte et corrige automatiquement les bruits de moteur dans le signal audio en combinant
    l'analyse du cepstre et la corrélation, sans besoin de définir manuellement une bande de fréquences.
    
    Paramètres :
    - data : signal audio (mono ou multi-canaux)
    - fe : fréquence d'échantillonnage
    - cepstre_threshold : seuil pour la détection des pics dans le cepstre
    - corr_threshold : seuil pour la détection de pics dans la corrélation
    
    Retour :
    - corrected_data : signal avec les bruits moteurs corrigés
    """


 # *** Partie 1 : Analyse par Cepstre ***
    print("Étape 1 : Analyse par Cepstre")

    # Calcul du spectrogramme à l'aide de la fonction spec
    f, t, Zxx = spec(data, fe)

    # Calculer l'amplitude spectrale moyenne pour chaque colonne (temps)
    magnitude_spectrum = np.abs(Zxx)

    # Calculer le cepstre en prenant la FFT inverse du log de l'amplitude spectrale
    log_spectrum = np.log(magnitude_spectrum + 1e-10)  # Ajout d'une petite valeur pour éviter log(0)
    cepstre = np.real(np.fft.ifft(log_spectrum, axis=0))

    # Détection automatique des pics dans le cepstre
    cepstre_mean = np.mean(cepstre, axis=1)
    peak_indices = np.where(cepstre_mean > cepstre_threshold * np.max(cepstre_mean))[0]

    # Exclure les pics avec des quefrencies hors d'une plage réaliste
    quefrencies = np.fft.fftfreq(len(cepstre_mean), 1/fe)
    valid_peak_indices = [idx for idx in peak_indices if freq_min < 1/quefrencies[idx] < freq_max]

    if len(valid_peak_indices) == 0:
        print("Aucun pic significatif détecté dans le cepstre.")
    else:
        print(f"Périodes détectées dans le cepstre (indices valides) : {valid_peak_indices}")

        # Atténuation des pics détectés dans le domaine cépstral
        cepstre_filtered = np.copy(cepstre)
        cepstre_filtered[valid_peak_indices, :] = 0  # Suppression des pics

        # Reconstruction du spectrogramme corrigé
        log_spectrum_filtered = np.fft.fft(cepstre_filtered, axis=0)
        spectrum_corrected = np.exp(log_spectrum_filtered)

        # Conserver la phase originale
        Zxx_corrected = spectrum_corrected * np.exp(1j * np.angle(Zxx))

        # Recalculer le signal temporel à partir du spectrogramme corrigé
        data = i_spec(Zxx_corrected, fe, t, len(data))

    # *** Partie 2 : Analyse par Corrélation ***
    print("Étape 2 : Analyse par Corrélation")

    # Corrélation du signal avec lui-même pour détecter les répétitions périodiques
    correlation = correlate(data, data, mode='full')
    correlation = correlation[len(correlation)//2:]  # On garde la moitié causale

    # Détection automatique des périodes répétitives dans la corrélation
    peaks = np.where(correlation > corr_threshold * np.max(correlation))[0]

    # Calculer les périodes associées à chaque pic
    periods = peaks / fe

    # Limiter l'analyse des pics aux périodes réalistes pour les bruits moteurs
    valid_peaks = [peak for peak, period in zip(peaks, periods) if freq_min < 1 / period < freq_max]

    if len(valid_peaks) == 0:
        print("Aucun bruit moteur détecté via la corrélation.")
        return data  # Pas de correction si aucun pic significatif n'est trouvé

    print(f"Bruit moteur détecté à des fréquences de {1 / periods[valid_peaks]} Hz")

    # Suppression des composantes périodiques détectées
    corrected_data = np.copy(data)
    for peak in valid_peaks:
        # Atténuation des composantes périodiques par filtrage des pics dans le signal
        corrected_data[peak:] -= data[:len(data)-peak]

    return corrected_data

"""affichage"""

def plot_data(fe,data,mean_data, std_data):
    
    """
    Affiche les données filtrées et les écarts-types.
    
    Paramètres :
    fe : int
        Fréquence d'échantillonnage
    data : ndarray
        Signal audio
    mean_data : ndarray
        Moyenne du signal pour chaque voie
    std_data : ndarray
        Écart-type du signal pour chaque voie
    
    Sortie :
    None
    """
    
    if len(data.shape) == 1:
        
        t = np.linspace(0, np.size(data)/fe, np.size(data))
       
        plt.figure()
        plt.plot(t, data)
        plt.plot(t, (data/data)*mean_data)
        plt.plot(t, (data/data)*std_data)
        plt.plot(t, -(data/data)*std_data)
        plt.plot(t, 5*(data/data)*std_data)
        plt.plot(t, -5*(data/data)*std_data)
        
    else:
        
        t = np.linspace(0, data.shape[0]/fe, data.shape[0])
        
        print("Il y a " + str(data.shape[1]) + " voies")
        voies = input("quelles voies ? (toutes = all) ")
        if voies == "all":
            plt.figure()
            plt.plot(t, data)
        else:
            voies = int(voies)-1
            plt.figure()
            plt.plot(t, data[:,voies])
            plt.plot(t, np.ones_like(data[:,voies])*mean_data[voies])
            plt.plot(t, np.ones_like(data[:,voies])*std_data[voies])
            plt.plot(t, -1*np.ones_like(data[:,voies])*std_data[voies])
            plt.plot(t, 5*np.ones_like(data[:,voies])*std_data[voies])
            plt.plot(t, -5*np.ones_like(data[:,voies])*std_data[voies])
            

def plot_data_brute(fe, data):
    """
    Trace le signal brut en fonction du temps pour des données mono ou multi-canaux.
    
    fe : fréquence d'échantillonnage
    data : données du signal (peut être mono ou multi-canaux)

    Retour : Aucun (affichage du graphique)
    """
    # Si les données sont unidimensionnelles
    if len(data.shape) == 1:
        t = np.linspace(0, np.size(data)/fe, np.size(data))
        # plt.figure()
        plt.plot(t, data)
    else:
        # Si les données sont multidimensionnelles (multi-canaux)
        t = np.linspace(0, data.shape[0]/fe, data.shape[0])
        print("Il y a " + str(data.shape[1]) + " voies")
        voies = input("quelles voies ? (toutes = all) ")
        if voies == "all":
            # plt.figure()
            plt.plot(t, data)
        else:
            voies = int(voies) - 1
            # plt.figure()
            plt.plot(t, data[:, voies])




""" Autres """

# def dB_Spec(Spec, din = 0, Smin = 1):
#     """
#     Convertit le spectrogramme en décibels en fonction du paramètre d'influence.
    
#     Spec : spectrogramme (données complexes)
#     din : paramètre pour ajuster la mise à l'échelle (si din = 0, normalisation à l'échelle du minimum)

#     Retour : dB_Spec (spectrogramme en décibels)
#     """
    
#     # if Smin == 0:
#     #     Smin = np.maximum(np.min(abs(Spec)), 1e-10)
    
#     if din == 0:
#         dB_Spec = 10 * np.log10(abs(Spec)/Smin)
#     else:
#         dB_Spec = 10 * np.log10(((abs(Spec)/Smin) * 10**(din/10)) + 1e-10)
    
#     return dB_Spec


def dB_Spec(Spec, din=0, Smin=1):
    """
    Convertit le spectrogramme en décibels en fonction du paramètre d'influence.
    
    Spec : spectrogramme (données complexes)
    din : paramètre pour ajuster la mise à l'échelle (si din = 0, normalisation à l'échelle du minimum)
    Smin : valeur minimale pour la normalisation (par défaut, 1)

    Retour : dB_Spec (spectrogramme en décibels avec échelle personnalisée)
    """
    
    # Calcul de la magnitude du spectrogramme
    magnitude = np.abs(Spec)
    
    # Normalisation de la magnitude avec Smin
    magnitude_norm = magnitude / Smin
    
    # Calcul du spectrogramme en dB
    dB_Spec = 10 * np.log10(magnitude_norm + 1e-10)  # Ajout d'un petit epsilon pour éviter log(0)
    
    # Appliquer la dynamique (max à 100 dB, min ajusté à la valeur spécifiée)
    dB_min = np.min(dB_Spec)
    dB_max = np.max(dB_Spec)
    
    # Mise à l'échelle du spectre en dB entre 0 et 100 dB
    dB_Spec = (dB_Spec - dB_min) * (100 / (dB_max - dB_min))
    
    # Si une dynamique 'din' est spécifiée, appliquer le seuil dynamique
    if din > 0:
        # Toute valeur inférieure à (100 - din) devient 0 dB
        dB_Spec[dB_Spec < (100 - din)] = 0
    
    return dB_Spec


def un_dB_spec(L, origine, Smin):
    """
    Convertit les décibels en valeur absolue linéaire.
    
    Spec : spectrogramme (données complexes)
    din : paramètre pour ajuster la mise à l'échelle (si din = 0, normalisation à l'échelle du minimum)

    Retour : dB_Spec (spectrogramme en décibels)
    """
    
    un_dB_Spec = Smin*(10**(L/10))
    
    mean_Zxx_phase = np.angle(origine)
    un_dB_Spec = un_dB_Spec *np.exp(1j * mean_Zxx_phase)

    
    return un_dB_Spec
    
    


def reduc_data(data, x_min, x_max, fe):
    """
    Réduit les données en fonction d'une plage temporelle spécifiée.
    
    data : données du signal (peut être mono ou multi-canaux)
    x_min : temps de début (en secondes)
    x_max : temps de fin (en secondes)
    fe : fréquence d'échantillonnage

    Retour : data_reduit (données réduites à la plage spécifiée)
    """
    if len(data.shape) == 1:
        data_reduit = data[int(np.round(fe * x_min)):int(np.round(fe * x_max))]    
    else:
        data_reduit = data[int(np.round(fe * x_min)):int(np.round(fe * x_max)), :]
    
    return data_reduit



""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
""" spectrograme """


def spec(data, fe, ram_max_go=50, f_min=100):
    """
    Calcule le spectrogramme d’un signal (mono ou multi-canaux) avec STFT.
    dt et df sont adaptés dynamiquement à la durée du signal. Mémoire maîtrisée.

    Paramètres :
    - data : ndarray (1D ou 2D), signal d’entrée
    - fe : float, fréquence d’échantillonnage (Hz)
    - ram_max_go : float, mémoire maximale allouée (en Go)

    Retour :
    - f : fréquences (Hz)
    - t : temps (s)
    - Zxx : spectrogramme complexe
    """

    duration = data.shape[0] / fe

    # --- Résolution temporelle dynamique ---
    def compute_dt(duration, dt_min=1e-7, dt_max=10, tau=5208.57):
        dt = 0.5*(dt_min + (dt_max - dt_min) * (1 - np.exp(-duration / tau)))
        return max((dt), 10/fe)

    # --- Résolution fréquentielle dynamique ---
    def compute_df(duration):
        return 1 + 24 * (1 - np.exp(-duration / 60))

    dt = compute_dt(duration)
    df = compute_df(duration)
    

    # --- Paramètres STFT ---
    taux = (fe/5)*1e-6 #limite la fréquence f_min

    min_nperseg = 2 ** int(np.floor(np.log2(fe / min(f_min, taux*fe))))
    nperseg_target = int(np.ceil(dt * fe))
    nperseg = 2 ** int(np.ceil(np.log2(max(nperseg_target, min_nperseg))))

    max_nperseg = int(0.2 * duration * fe) #limite nperseg pour ne pas etre plus grand que la durée max du signal
    if nperseg > max_nperseg:
        nperseg = 2 ** int(np.floor(np.log2(max_nperseg)))

    # --- Ajustement dynamique de `noverlap` pour optimiser la mémoire ---
    noverlap = nperseg - int(round(dt * fe))
    noverlap = max(0, min(noverlap, nperseg - 1))

    # --- Ajustement dynamique de `nfft` pour optimiser la mémoire ---
    nfft = max(nperseg, 2 ** int(np.ceil(np.log2(fe / df))))

    # --- Estimation mémoire ---
    est_frames = int(np.ceil((data.shape[0] - noverlap) / max(1, (nperseg - noverlap))))
    estimated_memory_bytes = est_frames * (nfft // 2 + 1) * 16  # complex128

    # --- Si mémoire trop élevée, ajuster les paramètres ---
    if estimated_memory_bytes > ram_max_go * 1e9:
        scale = np.sqrt(estimated_memory_bytes / (ram_max_go * 1e9))

        # Réduire nperseg, nfft et noverlap en fonction de la mémoire disponible
        nperseg = 2 ** int(np.floor(np.log2(nperseg / scale)))
        nperseg = max(min_nperseg, min(nperseg, 2 ** int(np.floor(np.log2(max_nperseg)))))
        noverlap = nperseg - int(round(dt * fe))
        noverlap = max(0, min(noverlap, nperseg - 1))

        # Ajuster nfft proportionnellement pour maintenir une bonne résolution fréquentielle
        nfft = max(nperseg, 2 ** int(np.ceil(np.log2(fe / df))))

    # --- Canal 0 si multicanal ---
    if data.ndim == 2:
        data = data[:, 0]

    # --- Calcul STFT ---
    f, t, Zxx = stft(data, window='hann', fs=fe,
                     nperseg=nperseg, noverlap=noverlap, nfft=nfft)
    
    # print(dt, df, taux, nperseg, noverlap/nperseg)
    
    return f, t, Zxx



def spec_adaptive_auto(data, fe, ram_max_go=50.0, dt_min=0.001, df_min=10.0):
    """
    Spectrogramme adaptatif haute résolution (STFT avec Zero Padding, Multitaper, CWT)
    avec réduction automatique des paramètres en cas de dépassement mémoire, 
    garantissant une résolution fréquentielle fine grâce au zero padding.

    Entrée :
    - data : 1D ou 2D ndarray, signal d'entrée
    - fe : fréquence d'échantillonnage (Hz)
    - ram_max_go : mémoire max disponible (Go)
    - dt_min : résolution temporelle minimale souhaitée (s)
    - df_min : résolution fréquentielle minimale souhaitée (Hz)

    Sortie :
    - f : vecteur de fréquences
    - t : vecteur de temps
    - Z : matrice temps-fréquence complexe
    """

    if data.ndim == 2:
        data = data[:, 0]
    N = len(data)
    T = N / fe
    max_bytes = ram_max_go * 1e9
    
    dt_min = max(dt_min, min(T*10**-3, 1))
    # df_min = df_min
    
    n = 8
    nperseg_min = min(2**int(np.log2(np.floor(0.1*N))) , 2**n)

    # Résolution temporelle et fréquentielle minimales
    R_t = fe * dt_min
    R_f = df_min * T

    #### === 1. STFT === ####
    if R_t >= 1 and R_f >= 1:
        # Calcul de nperseg en fonction de la résolution temporelle minimale
        nperseg = max(nperseg_min, 2 ** int(np.ceil(np.log2(dt_min * fe))))  # fenêtre min 32 points
    
        # Calcul de la résolution fréquentielle souhaitée en fonction de df_min
        df_target = min(df_min, fe / nperseg)
        
        # Calcul de nfft en fonction de la résolution fréquentielle cible
        nfft = max(nperseg, min(2 ** int(np.floor(np.log2(fe/2))) , 2 ** int(np.ceil(np.log2(fe/df_target)))))  # la taille de la FFT doit correspondre à la résolution fréquentielle
        
        if nfft/10 > nperseg:
            nperseg = 2**int(np.floor(np.log2(nfft/10)))
    
        # Définir un chevauchement en fonction de la résolution temporelle
        hop = max(1, int(np.round(dt_min * fe)))
        noverlap = nperseg - hop
        
    
        # Réduction dynamique jusqu'à acceptation mémoire
        while True:
            frames = int(np.ceil((N - noverlap) / max(1, (nperseg - noverlap))))
            est_bytes = frames * (nfft // 2 + 1) * 16
    
            # Si la mémoire estimée est inférieure ou égale à la mémoire disponible
            if est_bytes <= max_bytes:
                f, t, Z = stft(data, fs=fe, window='hann',
                               nperseg=nperseg, noverlap=noverlap, nfft=nfft)
                return f, t, Z
            
            # Calcul du facteur de réduction basé sur la mémoire
            scale_factor = (est_bytes / max_bytes) ** 0.5  # Réduction modérée mais proportionnelle
    
            # Appliquer la réduction proportionnelle sur nperseg et nfft (zero padding)
            nperseg_new = int(nperseg / scale_factor)
            nfft_new = int(nfft / scale_factor)  # Réduction de nfft
            nperseg_new = 2 ** int(np.ceil(np.log2(nperseg_new)))  # Assurer que nperseg est une puissance de 2
            nfft_new = 2 ** int(np.ceil(np.log2(nfft_new)))  # Assurer que nfft est une puissance de 2
            hop_new = max(1, int(hop / scale_factor))
            noverlap_new = nperseg_new - hop_new
    
            # Réestimer la mémoire avec les nouveaux paramètres
            frames_new = int(np.ceil((N - noverlap_new) / max(1, (nperseg_new - noverlap_new))))
            est_bytes_new = frames_new * (nfft_new // 2 + 1) * 16
    
            # Si la mémoire est suffisante avec les nouveaux paramètres, appliquer et retourner
            if est_bytes_new <= max_bytes:
                f, t, Z = stft(data, fs=fe, window='hann',
                               nperseg=nperseg_new, noverlap=noverlap_new, nfft=nfft_new)
                return f, t, Z
    
            # Si nperseg devient trop petit, arrêter la réduction
            if nperseg_new <= nperseg_min:
                break


    #### === 2. Multitaper === ####
    if R_f >= 1:
        freqs = np.arange(df_min, fe / 2, df_min)
        n_cycles = fe / df_min

        while True:
            power = tfr_array_multitaper(data[np.newaxis, :], sfreq=fe,
                                         freqs=freqs, n_cycles=n_cycles,
                                         time_bandwidth=4.0,
                                         output='complex')[0]
            t = np.linspace(0, T, power.shape[1])
            est_bytes = power.size * 16
            if est_bytes <= max_bytes:
                return freqs, t, power
            if len(freqs) <= 8:
                break
            freqs = freqs[::2]  # rééchantillonne en fréquence
            n_cycles = fe / (freqs[1] - freqs[0])

    #### === 3. CWT synchrosqueeze === ####
    Tx, Wx, freqs_cwt, *_ = ssq_cwt(data, fs=fe)
    est_bytes = Wx.size * 16
    if est_bytes <= max_bytes:
        t = np.arange(len(data)) / fe
        return freqs_cwt, t, Wx
    else:
        # Réduction via sous-échantillonnage (en dernier recours)
        shrink_factor = int(np.ceil(est_bytes / max_bytes))
        if shrink_factor < len(data):
            data_rs = data[::shrink_factor]
            fe_rs = fe / shrink_factor
            Tx, Wx, f_cwt, *_ = ssq_cwt(data_rs, fs=fe_rs)
            t = np.arange(len(data_rs)) / fe_rs
            est_bytes = Wx.size * 16
            if est_bytes <= max_bytes:
                return f_cwt, t, Wx

    #### === ERREUR GÉNÉRALE === ####
    raise MemoryError("Aucune méthode n’a pu s’ajuster sous la contrainte mémoire.")


def i_spec(Zxx, fe, t, f, N):
    """
    Reconstruit le signal temporel à partir du spectrogramme (Zxx) via iSTFT.
    Les résolutions dt et df sont déduites automatiquement (ici fixées à 1).

    Zxx : spectrogramme complexe
    fe : fréquence d'échantillonnage
    t : vecteur temps obtenu depuis spec
    N : longueur cible du signal

    Retour : signal reconstruit (1D ndarray)
    """
    
    dt = t[1]-t[0]
    df = f[1]-f[0]

    # Calcul des paramètres STFT
    nperseg = 2 ** int(np.ceil(np.log2(dt * fe)))
    nfft = 2 ** int(np.ceil(np.log2(fe / df)))
    noverlap = int(nperseg - round(dt * fe))

    # Reconstruction du signal
    _, x = istft(Zxx, window='hann', fs=fe, nperseg=nperseg, noverlap=noverlap, nfft=nfft)

    # Ajustement de la taille
    if x.size > N:
        return x[:N]
    elif x.size < N:
        return np.pad(x, (0, N - x.size), mode='constant')
    else:
        return x






""" emergence """

def calcul_emergence_locale(Zxx, t, temps_integr, fe):
    """
    Calcule l'émergence locale en comparant la puissance du signal aux voisins.

    Zxx : Magnitude complexe de la STFT
    t : vecteur temporel
    temps_integr : temps d'intégration pour le calcul des voisins
    fe : fréquence d'échantillonnage

    Retour : emergence_values (valeurs d'émergence locales), moving_average (moyenne glissante)
    """
    # Convertir la magnitude de la STFT en puissance
    power = np.abs(Zxx) ** 2
    
    # Nombre de voisins à prendre en compte pour le calcul de l'émergence
    dt = t[1] - t[0]
    num_neighbors = int(np.ceil(temps_integr / dt))
    
    # Initialiser une liste pour stocker les valeurs d'émergence
    emergence_values = []
    
    # Parcourir chaque fenêtre et calculer l'émergence par rapport aux voisins
    for i in range(num_neighbors, power.shape[1] - num_neighbors):
        current_power = np.mean(power[:, i])  # Puissance moyenne dans la fenêtre actuelle
        
        # Calculer la puissance moyenne des voisins spécifiés
        neighbor_powers = []
        for n in range(1, num_neighbors + 1):
            neighbor_powers.append(np.mean(power[:, i - n]))  # Fenêtres précédentes
            neighbor_powers.append(np.mean(power[:, i + n]))  # Fenêtres suivantes
        
        neighbor_power_mean = np.mean(neighbor_powers)  # Moyenne des puissances des voisins
        
        # Calculer l'émergence en dB
        emergence_db = 10 * np.log10(current_power / neighbor_power_mean)
        emergence_values.append(emergence_db)
    
    # Ajouter des valeurs nulles pour les premières et dernières fenêtres
    emergence_values = [0] * num_neighbors + emergence_values + [0] * num_neighbors
    
    # Créer une série Pandas et calculer la moyenne glissante
    emergence_series = pd.Series(emergence_values)
    moving_average = emergence_series.rolling(window=2 * num_neighbors, min_periods=1).mean()
    
    # # Tracer les résultats
    # plt.figure(figsize=(10, 6))
    # plt.plot(t, emergence_values, label="Émergence Acoustique (dB)")
    # plt.plot(t, moving_average, label="Moyenne Glissante")
    # plt.xlabel("Temps (s)")
    # plt.ylabel("Émergence (dB)")
    # plt.title(f"Émergence Acoustique par Proches Voisins (num_neighbors={num_neighbors}), avec temps d'integration de {temps_integr}")
    # plt.legend()
    # plt.show()
    
    return emergence_values, moving_average

def verifier_et_corriger_discontinuities(data, emergence, moving_average, t, discontinuity_threshold_seconds):
    """
    Vérifie et corrige les petites discontinuités dans l'émergence en fonction des voisins.

    data : signal d'origine
    emergence : valeurs d'émergence calculées
    moving_average : moyenne glissante des valeurs d'émergence
    t : vecteur temporel
    discontinuity_threshold_seconds : seuil de discontinuité en secondes

    Retour : corrected_mask (masque corrigé), cleaned_data (données nettoyées)
    """
    # Créer un masque où l'émergence dépasse la moyenne glissante
    interest_mask = np.array(emergence) > np.array(moving_average)

    # Initialiser les données nettoyées avec des zéros
    cleaned_data = np.zeros_like(data)
    
    # Calculer le seuil de discontinuité en nombre de points
    discontinuity_threshold = int(discontinuity_threshold_seconds / (t[1] - t[0]))

    # Parcourir le masque pour détecter et corriger les petites discontinuités
    for i in range(discontinuity_threshold, len(interest_mask) - discontinuity_threshold):
        if not interest_mask[i]:
            voisins_avant = interest_mask[i - discontinuity_threshold:i]
            voisins_apres = interest_mask[i + 1:i + 1 + discontinuity_threshold]

            # Si tous les voisins avant et après sont vrais, c'est une petite discontinuité
            if np.all(voisins_avant) and np.all(voisins_apres):
                interest_mask[i] = True  # Corriger cette valeur dans le masque

    # Appliquer le masque corrigé aux données nettoyées
    for i in range(len(interest_mask)):
        if interest_mask[i]:
            cleaned_data[:, i] = data[:, i]  # Conserver les valeurs de data
    
    return interest_mask, cleaned_data

def extraire_signaux_interet(cleaned_data, corrected_mask, t):
    """
    Extrait les segments d'intérêt basés sur le masque corrigé.

    cleaned_data : données nettoyées après correction
    corrected_mask : masque corrigé des segments d'intérêt
    t : vecteur temporel

    Retour : signals_interet (liste des segments d'intérêt et leurs temps correspondants)
    """
    segments = []
    in_segment = False
    start_idx = 0

    # Identifier les segments d'intérêt dans le masque corrigé
    for i in range(len(corrected_mask)):
        if corrected_mask[i] and not in_segment:
            in_segment = True
            start_idx = i
        elif not corrected_mask[i] and in_segment:
            in_segment = False
            end_idx = i
            segments.append((start_idx, end_idx))
    
    # Ajouter le dernier segment s'il se termine par un segment d'intérêt
    if in_segment:
        segments.append((start_idx, len(corrected_mask)))
    
    # Extraire chaque segment d'intérêt et son temps correspondant
    signals_interet = []
    for start_idx, end_idx in segments:
        signal_segment = cleaned_data[start_idx:end_idx]
        time_segment = t[start_idx:end_idx]
        signals_interet.append((signal_segment, time_segment))
    
    return signals_interet