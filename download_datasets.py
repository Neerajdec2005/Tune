import requests
import os

ravdess_url = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip"
common_voice_url = "https://mozilla-common-voice-datasets.s3.dualstack.us-west-2.amazonaws.com/cv-corpus-17.0-2024-03-15/cv-corpus-17.0-2024-03-15-en.tar.gz"
indian_accent_url = "https://www.openslr.org/resources/93/IndianEnglishSpeechCorpus.zip"

os.makedirs('datasets', exist_ok=True)

print("Downloading RAVDESS dataset...")
response = requests.get(ravdess_url, stream=True)
with open('datasets/Audio_Speech_Actors_01-24.zip', 'wb') as f:
    for chunk in response.iter_content(chunk_size=8192):
        f.write(chunk)
print("RAVDESS downloaded.")

print("Downloading Common Voice English dataset...")
response = requests.get(common_voice_url, stream=True)
with open('datasets/cv-corpus-17.0-2024-03-15-en.tar.gz', 'wb') as f:
    for chunk in response.iter_content(chunk_size=8192):
        f.write(chunk)
print("Common Voice English downloaded.")

print("Downloading Indian English Speech Corpus...")
response = requests.get(indian_accent_url, stream=True)
with open('datasets/IndianEnglishSpeechCorpus.zip', 'wb') as f:
    for chunk in response.iter_content(chunk_size=8192):
        f.write(chunk)
print("Indian English Speech Corpus downloaded.")

print("Datasets collected.")