import pandas as pd
from skmultiflow.data import WaveformGenerator
from skmultiflow.data import HyperplaneGenerator

def generate_data(stream, sample_size : int, output_path : str) -> pd.DataFrame:
    X, y = stream.next_sample(batch_size=sample_size)
    
    df = pd.DataFrame(X)
    df["target"] = y

    df.to_csv(output_path, index=False)

    return df

sample_size = 100000

waveform_stream = WaveformGenerator()
hyperplane_stream = HyperplaneGenerator(mag_change=0.001) #mag_change != 0 for concept drift MOA bak 

waveform_df = generate_data(waveform_stream, sample_size, "DataSets/WaveformDataset.csv")
hyperplane_df = generate_data(hyperplane_stream, sample_size, "DataSets/HyperplaneGenerator.csv")