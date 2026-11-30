import os
import pandas as pd

input_folder = "data/raw"
output_folder = "data/cropped"

os.makedirs(output_folder, exist_ok=True)

for file in os.listdir(input_folder):
    if file.endswith(".xlsx"):
        input_path = os.path.join(input_folder, file)
        print(input_path)

        try:
            df = pd.read_excel(input_path, header=None)

            if len(df) < 248000:
                print(file, len(df))
                continue

            df_final = df.iloc[168000:216000, 0:16]

            df_final = df_final.apply(pd.to_numeric, errors="coerce")

            df_final.columns = [f"AS{i}" for i in range(1, 17)]

            output_path = os.path.join(
                output_folder,
                os.path.splitext(file)[0] + "_1s.xlsx"
            )

            df_final.to_excel(output_path, index=False)

            print(output_path, df_final.shape)

        except Exception as e:
            print(file, str(e))

print("done")
