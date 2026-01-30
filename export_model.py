import joblib
import numpy as np
import os

def export_mlp_to_c(model, scaler, filename="model_weights.h"):
    print(f"Exporting model to {filename}...")

    # Extract weights and biases
    # coefs_ is a list of weight matrices: [Input-Hidden1, Hidden1-Hidden2, ..., HiddenN-Output]
    # intercepts_ is a list of bias vectors

    weights = model.coefs_
    biases = model.intercepts_

    # Extract Scaler params
    scale_mean = scaler.mean_
    scale_var = scaler.var_
    scale_std = np.sqrt(scale_var)

    with open(filename, "w") as f:
        f.write("#ifndef MODEL_WEIGHTS_H\n")
        f.write("#define MODEL_WEIGHTS_H\n\n")

        # 1. Scaler Parameters
        f.write("// StandardScaler Parameters\n")
        f.write(f"const int N_FEATURES = {len(scale_mean)};\n")

        f.write("const float SCALER_MEAN[] = {")
        f.write(", ".join(f"{x:.6f}" for x in scale_mean))
        f.write("};\n\n")

        f.write("const float SCALER_STD[] = {")
        f.write(", ".join(f"{x:.6f}" for x in scale_std))
        f.write("};\n\n")

        # 2. MLP Structure
        layer_sizes = [w.shape[0] for w in weights] + [weights[-1].shape[1]]
        f.write("// MLP Architecture: " + " -> ".join(map(str, layer_sizes)) + "\n")
        f.write(f"const int NUM_LAYERS = {len(weights)};\n")
        f.write("const int LAYER_SIZES[] = {" + ", ".join(map(str, layer_sizes)) + "};\n\n")

        # 3. Weights and Biases (Renamed to avoid 'B1' which is an ESP32 Binary macro)

        # Layer 1 (Input -> Hidden)
        w1 = weights[0]
        b1 = biases[0]
        f.write(f"const float FW1[{w1.shape[0]}][{w1.shape[1]}] = {{\n")
        for row in w1:
            f.write("    {" + ", ".join(f"{x:.6f}" for x in row) + "},\n")
        f.write("};\n")
        f.write(f"const float FB1[{b1.shape[0]}] = {{")
        f.write(", ".join(f"{x:.6f}" for x in b1))
        f.write("};\n\n")

        # Layer 2 (Hidden -> Hidden2)
        w2 = weights[1]
        b2 = biases[1]
        f.write(f"const float FW2[{w2.shape[0]}][{w2.shape[1]}] = {{\n")
        for row in w2:
            f.write("    {" + ", ".join(f"{x:.6f}" for x in row) + "},\n")
        f.write("};\n")
        f.write(f"const float FB2[{b2.shape[0]}] = {{")
        f.write(", ".join(f"{x:.6f}" for x in b2))
        f.write("};\n\n")

        # Layer 3 (Hidden2 -> Output)
        w3 = weights[2]
        b3 = biases[2]
        f.write(f"const float FW3[{w3.shape[0]}][{w3.shape[1]}] = {{\n")
        for row in w3:
            f.write("    {" + ", ".join(f"{x:.6f}" for x in row) + "},\n")
        f.write("};\n")
        f.write(f"const float FB3[{b3.shape[0]}] = {{")
        f.write(", ".join(f"{x:.6f}" for x in b3))
        f.write("};\n\n")

        f.write("#endif // MODEL_WEIGHTS_H\n")

if __name__ == "__main__":
    # Load model
    path_root = "/Users/puspo/Downloads/archive/esp32_fall_detector"
    model_path = os.path.join(path_root, "best_model.pkl")
    scaler_path = os.path.join(path_root, "scaler.pkl")

    if os.path.exists(model_path) and os.path.exists(scaler_path):
        mlp = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        export_mlp_to_c(mlp, scaler, os.path.join(path_root, "model_weights.h"))
    else:
        print("Model files not found!")
