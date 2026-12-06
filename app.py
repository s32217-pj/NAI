
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from models.HousePriceModel import HousePriceModel


# Page configuration
st.set_page_config(
    page_title="House Price Evaluator",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction")
st.write("Train and evaluate a neural network for house price prediction.")

# Initialize model
if "house" not in st.session_state:
    st.session_state.house = None

if "trained" not in st.session_state:
    st.session_state.trained = False


# Sidebar - model configuration
st.sidebar.header("Model configuration")

epochs = st.sidebar.slider(
    "Training epochs",
    min_value=10,
    max_value=500,
    value=100,
    step=10
)

test_size = st.sidebar.slider(
    "Test data ratio",
    min_value=0.1,
    max_value=0.4,
    value=0.25,
    step=0.05
)

random_state = st.sidebar.number_input(
    "Random state",
    min_value=0,
    max_value=1000,
    value=31
)


# Model training
st.header("1. Model training")

if st.button("Train model", type="primary"):

    with st.spinner("Training model..."):

        house = HousePriceModel()

        house.load_data(
            test_size=test_size,
            random_state=random_state
        )

        house.build()

        history = house.model.fit(
            house.X_train,
            house.y_train,
            epochs=epochs,
            batch_size=16,
            validation_split=0.2,
            verbose=0
        )

        house.history = history

        st.session_state.house = house
        st.session_state.trained = True

    st.success("Model trained successfully!")


# Model evaluation
if st.session_state.trained:

    house = st.session_state.house

    st.divider()

    st.header("2. Model evaluation")

    metrics = house.get_metrics()

    col1, col2, col3 = st.columns(3)

    col1.metric("MSE", f"{metrics['MSE']:.4f}")
    col2.metric("MAE", f"{metrics['MAE']:.4f}")
    col3.metric("RMSE", f"{metrics['RMSE']:.4f}")

    st.caption("Metrics calculated on the test dataset.")

    # Training history
    st.subheader("Training history")

    history_df = pd.DataFrame(house.history.history)

    st.line_chart(
        history_df[["loss", "val_loss"]],
        x_label="Epoch",
        y_label="MSE"
    )

    st.divider()

    # Predictions
    st.header("3. Predictions")

    predictions = house.predict(house.X_test).flatten()

    results = pd.DataFrame({
        "Actual price": house.y_test,
        "Predicted price": predictions,
        "Difference": house.y_test - predictions
    })

    st.subheader("Prediction results")

    st.dataframe(
        results.head(20),
        use_container_width=True
    )

    # Actual vs predicted chart
    st.subheader("Actual vs predicted prices")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(
        house.y_test,
        predictions,
        alpha=0.6
    )

    min_price = min(house.y_test.min(), predictions.min())
    max_price = max(house.y_test.max(), predictions.max())

    ax.plot(
        [min_price, max_price],
        [min_price, max_price],
        color="red",
        linestyle="--",
        label="Perfect prediction"
    )

    ax.set_xlabel("Actual prices")
    ax.set_ylabel("Predicted prices")
    ax.set_title("Actual vs predicted house prices")
    ax.legend()

    st.pyplot(fig)

    st.divider()

    # Single prediction
    st.header("4. Predict a house price")

    st.write("Enter house features to predict its price.")

    with st.form("prediction_form"):

        input_values = []

        for i in range(house.X_train.shape[1]):

            value = st.number_input(
                f"Feature {i + 1}",
                value=float(house.X_train[:, i].mean()),
                key=f"feature_{i}"
            )

            input_values.append(value)

        submitted = st.form_submit_button("Predict price")

    if submitted:

        input_data = np.array([input_values])

        prediction = house.predict(input_data)[0][0]

        st.success(f"Predicted house price: {prediction:.2f}")

else:

    st.info("Train the model to see evaluation results.")
