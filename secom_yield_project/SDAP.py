import pandas as pd

# Read the data
df = pd.read_csv(
    ""C:\Users\91996\Downloads\msc books and reference\IIT KGP\secom_yield_project\secom dataset\secom.data",
    sep=r"\s+",       # Split on one or more spaces
    header=None,      # No column names in the file
    na_values="NaN"   # Convert "NaN" strings to missing values 
)
# Display basic information
print(df.head())
print(df.shape)
print(df.info())