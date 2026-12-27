import pandas as pd
import numpy as np

def prepare_features(df):
    df = df.copy()

    df['log_wage'] = np.log(df['wage'])

    df['gender'] = df['gender'].map({'male': 0, 'female': 1})
    df['union'] = df['union'].map({'no': 0, 'yes': 1})

    for col in ['education', 'age']:
        df[col + '_z'] = (df[col] - df[col].mean()) / df[col].std()

    dummy = pd.get_dummies(
        df['occupation'],
        prefix='occupation',
        drop_first=True,
        dtype=int
    )

    df = pd.concat([df, dummy], axis=1)

    df = df.drop(columns=['wage', 'education', 'age', 'occupation'])

    return df