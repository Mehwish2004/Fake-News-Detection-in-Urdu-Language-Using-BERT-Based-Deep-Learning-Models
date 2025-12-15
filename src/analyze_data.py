import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def analyze_data():
    # Define paths
    data_path = 'data/Ax-to-Grind-Urdu-Dataset-main/Combined .csv'
    plots_dir = 'plots'
    
    # Create plots directory if it doesn't exist
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)

    print(f"Loading dataset from {data_path}...")
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"Error: File not found at {data_path}")
        return

    # Basic Info
    print("\n--- Dataset Info ---")
    print(df.info())
    
    print("\n--- First 5 Rows ---")
    print(df.head())
    
    print("\n--- Column Names and Types ---")
    print(df.dtypes)
    
    print("\n--- Missing Values ---")
    print(df.isnull().sum())

    # Label Distribution
    print("\n--- Label Distribution ---")
    print(df['Label'].value_counts())
    
    plt.figure(figsize=(8, 6))
    sns.countplot(x='Label', data=df)
    plt.title('Distribution of Fake vs Real News')
    plt.savefig(os.path.join(plots_dir, 'label_distribution.png'))
    print(f"Label distribution plot saved to {os.path.join(plots_dir, 'label_distribution.png')}")
    plt.close()

    # Text Length Analysis
    # Assuming 'News Items' is the text column based on previous inspection
    if 'News Items' in df.columns:
        df['text_length'] = df['News Items'].apply(lambda x: len(str(x)))
        
        print("\n--- Text Length Statistics ---")
        print(df['text_length'].describe())
        
        plt.figure(figsize=(10, 6))
        sns.histplot(df['text_length'], bins=50, kde=True)
        plt.title('Distribution of Text Lengths (Characters)')
        plt.xlabel('Length')
        plt.savefig(os.path.join(plots_dir, 'text_length_distribution.png'))
        print(f"Text length distribution plot saved to {os.path.join(plots_dir, 'text_length_distribution.png')}")
        plt.close()
    else:
        print("Warning: 'News Items' column not found for text length analysis.")

if __name__ == "__main__":
    analyze_data()
