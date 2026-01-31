from src.Preprocessing import load_and_preprocess_data
from src.Train_model import train_random_forest
from src.Evaluation import evaluate_model

DATA_PATH = "HR-Employee-Attrition.csv"

def main():
    X_train, X_test, y_train, y_test = load_and_preprocess_data(DATA_PATH)

    model = train_random_forest(X_train, y_train)

    # final chosen threshold
    evaluate_model(model, X_test, y_test, threshold=0.3)

if __name__ == "__main__":
    main()
