import soundfile as sf 
from scipy.signal import welch, stft, hilbert , correlate , butter, sosfiltfilt
from scipy.signal.windows import hann
from scipy.stats import skew , kurtosis 
import matplotlib.pyplot as plt 
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view 
from pathlib import Path
import pandas as pd 
from concurrent.futures import ProcessPoolExecutor
import re

def feature_extracton(x, fs):
    # Converted to float
    x = x.astype(np.float64)
    # Removeed DC offset
    x = x - np.mean(x)
    #  Machine Epsilon for Numerical stability
    EPS = 1e-15
    #creating dictionary 
    features={}
    #Time domain features 

    # Root mean square 

    RMS=np.sqrt(np.mean(x**2))
    features["RMS"] = RMS 

    #Crest factor 

    peak=np.max(np.abs(x))
    crestfactor= peak / RMS if RMS > EPS else np.nan 
    features["crest factor"]= crestfactor 

    # Shape  factor 

    mean_absol= np.mean(np.abs(x))
    shape_fctr=RMS / mean_absol if mean_absol > EPS else np.nan 
    features["shape factor"]= shape_fctr

    # kurtosis  

    kurtosis_1= kurtosis(   x,    fisher=True,  bias=False ,nan_policy="propagate",)
    features["Kurtosis"]= kurtosis_1

    # Zero crossing   rate

    zc_rate= np.mean(np.signbit(x[1:]) !=np.signbit(x[:-1]))
    features["zero crossing rate "]= zc_rate

    #The autocorrelation peak

    acorrelation = correlate(x, x,mode = "full", method = "fft" )
    #keeping+ve lags 
    acorrelation = acorrelation[len(x)-1:]
    #normalizing 
    acorrelation = acorrelation / acorrelation[0]
    #first second for this
    lag_max = min(fs, len(x)-1)
    autocor_peak = np.max( np.abs(acorrelation [1:lag_max+1]))
    features["autocoorelation peak"]= autocor_peak 

    # welch and  psd features 

    #PSD 

    frequencies, psd = welch(x,  fs=fs , nperseg=2048,noverlap=1024)

    # Removing the  zerofrequency bin
    p_mask = frequencies > 0
    f = frequencies[p_mask]
    p = psd[p_mask]
    total_psd = np.sum(p)

    #psd centorid
    psd_centroid = np.sum(f * p) / total_psd
    features["psd centroid"]= psd_centroid 

    # psd flatness
    psd_flatness = (np.exp(np.mean(np.log(p + EPS) )) / ( np.mean(p) + EPS ))
    features["psd flatness"] = psd_flatness

    #psd   entropy 
    probability = p / total_psd
    psd_entropy = (-np.sum(probability *  np.log(probability + EPS)) / np.log(len(probability)))
    features["psd entropy"]= psd_entropy 

    #spectral slope
    psd_db = 10 * np.log10(p + EPS)
    spec_slope = np.polyfit(f / 1000,psd_db, 1)[0]
    features["spectral slope"]= spec_slope 

    #  relative band power

    #250 to 500 Hz
    band_mask = (frequencies >= 250) & (frequencies < 500)
    relband_1 = (np.sum(psd[band_mask]) / total_psd if fs/2 >= 500 else np.nan)
    features["realband 1"]= relband_1
    #1000 to 2000 Hz
    band_mask = (frequencies >= 1000) & (frequencies < 2000)
    relband_2 = ( np.sum(psd[band_mask]) / total_psd if fs/2 >= 2000 else np.nan)
    features["realband_2"]= relband_2

    #4000 to 6000 Hz
    band_mask = (frequencies >= 4000) & (frequencies < 6000)
    relband_3 = (np.sum(psd[band_mask]) / total_psd if fs/2 >= 6000 else np.nan)
    features["realband_3"]= relband_3

    #6000 to 8000 Hz 
    band_mask = (frequencies >= 6000) & (frequencies < 8000)
    relband_4 = (np.sum(psd[band_mask]) / total_psd if fs/2 >= 8000 else np.nan)
    features["realband_4"]= relband_4 

    #FFT
    frequencies_ft, times , Zxx = stft(x,  fs=fs,  window="hann",  nperseg=1024, noverlap=768,nfft=None, boundary=None, padded=False )

    magnitude = np.abs(Zxx)
    positive_mask = frequencies_ft > 0

    magnitude = magnitude[positive_mask, :]
    frequencies_ft = frequencies_ft[positive_mask]

    frame_sum = np.sum(magnitude, axis=0)
    normalized_mag = magnitude / (frame_sum[None, :] + EPS)

    #spectral flux
    magnitude_difference = np.diff(normalized_mag,axis=1)
    positive_difference = np.maximum( magnitude_difference,0)
    flux_values = np.sqrt( np.sum(positive_difference**2, axis=0))
    spec_flux = np.mean(flux_values)
    features["spectral flux"]= spec_flux
  
    #max  spectral flux
    specflux_max = np.max(flux_values)
    features["spectral flux max"]= specflux_max
   

    # frame energy std 
    nperseg = 1024
    noverlap = 768
    hop = nperseg - noverlap

    frames = sliding_window_view(x,nperseg)[::hop]
    window = hann(nperseg,sym=False)
    frame_E = np.sum((frames *window)**2,axis=1) / np.sum(window**2)
    frameE_std = np.std(frame_E)
    frame_E_mean = np.mean(frame_E)
    frame_E_coeff_variation = (frameE_std /frame_E_mean if frame_E_mean > EPS else np.nan)
    features["frame energy coeff of variation"]= frame_E_coeff_variation

    #spectral centroid std
    frame_centroids = np.sum(frequencies_ft[:, None] * magnitude,axis=0) / (frame_sum + EPS)
    spec_centroid_std = np.std(frame_centroids)
    features["spectral centroid standard deviation"]= spec_centroid_std
   

    #average spectral flatness
    geo_mean = np.exp(np.mean( np.log(magnitude + EPS),axis=0))
    arith_mean = np.mean(magnitude,axis=0)
    frame_flatness = (geo_mean / (arith_mean + EPS))
    spec_flatness_mean = np.mean(frame_flatness)
    features["stft mean spectral flatness"]= spec_flatness_mean


    #spectral entropy std
    frame_power = magnitude**2
    sum_frame_power = np.sum(frame_power,axis=0)
    frame_probability = (frame_power / (sum_frame_power[None, :] + EPS))
    frame_entropy = -np.sum(frame_probability * np.log(frame_probability + EPS),axis=0) / np.log(magnitude.shape[0])
    spec_entropy_std = np.std(frame_entropy)
    features["stft entropy std"]= spec_entropy_std

    #HILBERT TRANSFORM  FEATURES
    #hilbert transform 
    analytical_signal=hilbert(x)
    envelope=np.abs(analytical_signal)


    #envelope coefficient of variation
    envelope_mean = np.mean(envelope)
    envelope_std = np.std(envelope)
    coeff_v_envelope = envelope_std / envelope_mean if envelope_mean > EPS else np.nan
    features["envelope coeff of variation"]= coeff_v_envelope
  

    #envelope kurtosis
    envelope_kurtosis = kurtosis ( envelope, fisher=True, bias=False)
    features["envelope kurtosis"]= envelope_kurtosis
   
    # specific band envelope kurtosis
    sos_b1 = butter(4, [5, 50], btype="bandpass", fs=fs, output="sos")
    sos_b2 = butter(4, [50, 200], btype="bandpass", fs=fs, output="sos")
    sos_b3 = butter(4, [200, 1000], btype="bandpass", fs=fs, output="sos")

    env_b1 = sosfiltfilt(sos_b1, envelope)
    env_b2 = sosfiltfilt(sos_b2, envelope)
    env_b3 = sosfiltfilt(sos_b3, envelope)

    env_b1_kurtosis = kurtosis(env_b1, fisher=True , bias=False)
    env_b2_kurtosis =kurtosis(env_b2, fisher=True, bias=False)
    env_b3_kurtosis = kurtosis(env_b3 , fisher=True, bias=False)
    features["envelope band 1 (5 to 50 Hz) kurtosis:"]= env_b1_kurtosis
    features["envelope band2 (50 to 200 Hz) kurtosis:"]= env_b2_kurtosis
    features["envelope band 3 (200 to 1000 Hz) kurtosis:"]= env_b3_kurtosis

    #envelope psd 
    ENV_PSD_NPERSEG = 8192
    TINY = 1e-20
    n = min(ENV_PSD_NPERSEG, len(envelope))
    env_freq, env_psd = welch(envelope, fs=fs, nperseg=n)
    #removing zero f 
    mask = env_freq > 0
    env_f = env_freq[mask]
    env_p = env_psd[mask]
    #dom modul frequency
    env_dominant_modulation = float(env_f[np.argmax(env_p)]) if np.sum(env_p) > TINY else np.nan
    features["dominant modulation frequency"]= env_dominant_modulation
  
    # strongest spectral peak: median PSD level
    median_psd = float(np.median(env_p))
    envspec_peak_to_median = float(np.max(env_p) / median_psd) if median_psd > TINY else np.nan
    features["envelope peak to median ratio"]= envspec_peak_to_median

    #skewness 
    amplitude_skewness= skew( x,  axis=None, bias=False,)
    features["amplitude skewness"]= amplitude_skewness

    #hilbert env skewness
    hilbert_env_skewness = skew( envelope, axis=None, bias=False)
    features["hilbert envelope skewness"]= hilbert_env_skewness
  

    # Peak and mean absolute amplitude
    #impulse factor
    impulse_factor = peak / mean_absol if mean_absol> 0 else np.nan
    features["impulse factor"]= impulse_factor


    # clearance factor
    clearance_denominator = np.mean(np.sqrt(np.abs(x)))**2
    clearance_factor =(peak / clearance_denominator if clearance_denominator > 0 else np.nan)
    features["clerence factor"]= clearance_factor 
  
    return features

#------------------------------------------------------------------------------------------------------------------------


#file paths

DATA_FOLDER = Path( r"C:your wav path")
OUTPUT_CSV = Path( r"C:your output csv path ")

# Number of CPU processes
MAX_WORKERS = 7

# Save results after every 25 WAV files

SAVE_EVERY = 25

#numerical order saving based on the parth 

def sorting_function(path):
    parts =re.split(r"(\d+)", str(path))
    return[
        (0,int(part)) if part.isdigit()
        else(1,part.lower())
        for part in parts
    ]


#one wav file at a time

def process_file(file_path):

    try:  
         # Identify normal or abnormal
        label_folder = file_path.parent.name.lower()
        if label_folder == "normal":
            label = 0
        #if folder is not normal 
        elif label_folder in ["abnormal",  "anomaly"]:
            label = 1
        #if folder is not found 
        else:
            return [],  "Unknown label: " + str(file_path)
        
        # Finding a  machine id  foder
        id_index = next(
            (i for i, part in enumerate(file_path.parts)
             if part.lower().startswith( "id_")),
            None)

        if id_index is None or id_index == 0:
            return [], "Machine ID not found : " + str(file_path)

        # Identifying the machine type and the machine id 
        machine_type = file_path.parts[id_index - 1]

        machine_id = machine_type + "_"  + file_path.parts[id_index]

        # Reading the  WAV file
        audio, fs = sf.read(file_path, always_2d=True)
        rows = []

        # Processing every microphone (8 are total)
        for ch in range(audio.shape[1]):

            features =feature_extracton(audio[:, ch], fs)

            # Create one row for this microphone
            row =  {
                "machine_id": machine_id,
                "label": label,
                "file": str(file_path.relative_to(DATA_FOLDER)),
                "channel": ch}

            row.update(features)

            rows.append(row)

        return rows, None

    except Exception as error:

        return [], f"ERROR: {file_path} | {error } "


#  parallel processing

def main():

    # Find and sort all WAV files
    files = sorted(DATA_FOLDER.rglob("*.wav"), key=sorting_function)

    total_files = len(files)

    print("\nTOTAL WAV FILES:", total_files)
    print("CPU WORKERS:", MAX_WORKERS)

    if total_files == 0:
        print("No WAV files found check your folder path again.")
        return

    # Store results temporarily
    batch_data = []

    # Track whether CSV has been created
    first_save = True

    # Start parallel processing
    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        results = executor.map(
            process_file,
            files,
            chunksize=1)

        # Collect results as files finish
        for count, (rows, error) in enumerate(results, start=1):
            if error:
                print(error)
            batch_data.extend(rows)

            # Display progress and save periodically
            if count % SAVE_EVERY == 0 or count == total_files:

                if batch_data:

                    batch_df = pd.DataFrame(batch_data)

                    batch_df.to_csv(
                        OUTPUT_CSV,
                        mode="w" if first_save else "a",
                        header=first_save,
                        index=False)

                    first_save = False

                    batch_data.clear()

                print(
                    f"Progress: {count}/{total_files} WAV files processed")

  #checking csv

    if first_save:
        print("\nNo valid recordings were processed.")
        return

    df = pd.read_csv(OUTPUT_CSV)

    print(" process complete")

    print("total WAV files: ", total_files)
    print("total rows in  csv :", len(df))
    print(" total features and columns  : ", len(df.columns))

    print("\nCSV is saved at : ")
    print(OUTPUT_CSV)

    print( "\nfirst five rows are :")
    print(df.head())

    print(" \nmachine ids : ")
    print(df["machine_id"].unique())

    print(" \nlabels :")
    print(df["label"].value_counts())

    print("\nchannels :")
    print(df["channel"].value_counts())

    print("\nmissing  values: ")
    print(df.isna().sum())

if __name__ == "__main__":
    main()
