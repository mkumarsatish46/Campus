import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")

st.title("⚡ AI-Based Smart Campus Energy Analytics System")

# Load data
df = pd.read_excel("campus_energy.xlsx")
df['timestamp'] = pd.to_datetime(df['timestamp'])

# Aggregate daily energy
daily_energy = df.groupby('timestamp')['energy_kWh'].sum().reset_index()

# Sidebar navigation
page = st.sidebar.selectbox("Navigation", ["Overview", "Analytics", "Prediction","Smart Explorer"])

# =====================================================
# OVERVIEW PAGE
# =====================================================
if page == "Overview":

    st.subheader("📊 Key Performance Indicators")
    st.write("Model Used: XGBoost (R² ≈ 0.944)")

    total_energy = daily_energy['energy_kWh'].sum()
    avg_energy = daily_energy['energy_kWh'].mean()
    max_day = daily_energy.loc[daily_energy['energy_kWh'].idxmax()]
    min_day = daily_energy.loc[daily_energy['energy_kWh'].idxmin()]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("🔋 Total Energy (kWh)", f"{total_energy:,.0f}")
    col2.metric("📈 Avg Daily Energy", f"{avg_energy:,.0f}")
    col3.metric("🔥 Peak Day", str(max_day['timestamp'].date()))
    col4.metric("❄ Lowest Day", str(min_day['timestamp'].date()))

    st.subheader("📈 Daily Energy Trend")

    fig, ax = plt.subplots()
    ax.plot(daily_energy['timestamp'], daily_energy['energy_kWh'])
    ax.set_xlabel("Date")
    ax.set_ylabel("Energy (kWh)")
    st.pyplot(fig)

    # Smart Insights
    st.subheader("💡 Smart Insights")

    if max_day['energy_kWh'] > avg_energy:
        st.write("• Peak energy usage significantly exceeds daily average.")
    if daily_energy['energy_kWh'].std() > 2000:
        st.write("• Energy usage shows high variability across days.")
    
    st.write("• Recommendation: Implement load balancing during peak days.")
    

# =====================================================
# ANALYTICS PAGE
# =====================================================
elif page == "Analytics":

    st.subheader("🏢 Building-wise Total Energy")

    building_energy = df.groupby('building')['energy_kWh'].sum().sort_values(ascending=False)

    fig1, ax1 = plt.subplots(figsize=(10,5))
    building_energy.plot(kind='bar', ax=ax1)
    ax1.set_ylabel("Energy (kWh)")
    st.pyplot(fig1)

    st.subheader("🌡 Energy vs Temperature")

    fig2, ax2 = plt.subplots()
    ax2.scatter(df['temperature_C'], df['energy_kWh'])
    ax2.set_xlabel("Temperature (°C)")
    ax2.set_ylabel("Energy (kWh)")
    st.pyplot(fig2)

    st.subheader("📅 Weekend vs Weekday Energy")

    weekend_analysis = df.groupby('is_weekend')['energy_kWh'].mean()

    fig3, ax3 = plt.subplots()
    weekend_analysis.plot(kind='bar', ax=ax3)
    ax3.set_xticklabels(["Weekday", "Weekend"], rotation=0)
    ax3.set_ylabel("Average Energy (kWh)")
    st.pyplot(fig3)

    st.subheader("📊 Monthly Energy Trend")

    monthly = df.groupby('month')['energy_kWh'].sum()

    fig4, ax4 = plt.subplots()
    monthly.plot(kind='bar', ax=ax4)
    ax4.set_ylabel("Energy (kWh)")
    st.pyplot(fig4)


# =====================================================
# PREDICTION PAGE
# =====================================================
elif page == "Prediction":

    st.subheader("🔮 Energy Forecast (Next 7 Days)")

    model = pickle.load(open("energy_model.pkl", "rb"))

    last_date = daily_energy['timestamp'].max()

    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=7)

    future_df = pd.DataFrame({'timestamp': future_dates})

    future_df['day'] = future_df['timestamp'].dt.day
    future_df['month'] = future_df['timestamp'].dt.month
    future_df['weekday'] = future_df['timestamp'].dt.weekday
    future_df['is_weekend'] = future_df['weekday'].apply(lambda x: 1 if x >= 5 else 0)

    X_future = future_df[['day','month','weekday','is_weekend']]
    future_df['Predicted_Energy'] = model.predict(X_future)

    st.write(future_df[['timestamp','Predicted_Energy']])

    fig5, ax5 = plt.subplots()
    ax5.plot(daily_energy['timestamp'], daily_energy['energy_kWh'], label="Historical")
    ax5.plot(future_df['timestamp'], future_df['Predicted_Energy'], label="Forecast")
    ax5.legend()
    ax5.set_ylabel("Energy (kWh)")
    st.pyplot(fig5)
    
    st.subheader("📊 Feature Importance")

    importances = model.feature_importances_
    features = ['day','month','weekday','is_weekend']

    importance_df = pd.DataFrame({
       'Feature': features,
     'Importance': importances
    }).sort_values(by='Importance', ascending=False)

    fig_imp, ax_imp = plt.subplots()
    ax_imp.bar(importance_df['Feature'], importance_df['Importance'])
    ax_imp.set_ylabel("Importance Score")
    st.pyplot(fig_imp)
    
     # Forecast interpretation
    st.subheader("📌 Forecast Interpretation")
    avg_future = future_df['Predicted_Energy'].mean()
    avg_past = daily_energy['energy_kWh'].mean()

    if avg_future > avg_past:
           st.write("⚠ Predicted energy consumption is expected to increase.")
    else:
           st.write("✅ Predicted energy consumption remains stable.")



# =====================================================
# SMART EXPLORER PAGE
# =====================================================
elif page == "Smart Explorer":

    st.subheader("📅 Date-Based Energy Explorer")

    # Date selector
    selected_date = st.date_input(
        "Select a Date",
        daily_energy['timestamp'].min()
    )

    filtered_df = df[df['timestamp'].dt.date == selected_date]

    if filtered_df.empty:
        st.warning("No data available for selected date.")
    else:
        total_day_energy = filtered_df['energy_kWh'].sum()

        st.metric("🔋 Total Energy on Selected Date", f"{total_day_energy:,.0f} kWh")

        st.subheader("🏢 Building-wise Energy Distribution")

        building_dist = filtered_df.groupby('building')['energy_kWh'].sum()

        # Bar chart
        fig_bar, ax_bar = plt.subplots(figsize=(10,5))
        building_dist.sort_values(ascending=False).plot(kind='bar', ax=ax_bar)
        ax_bar.set_ylabel("Energy (kWh)")
        st.pyplot(fig_bar)

        # Pie chart
        st.subheader("📊 Custom Building Energy Distribution")

        building_dist = filtered_df.groupby('building')['energy_kWh'].sum().sort_values(ascending=False)

         # Multi-select for buildings
        selected_buildings = st.multiselect(
         "Select Buildings for Pie Chart",
         options=building_dist.index,
         default=building_dist.head(5).index
           )

        if selected_buildings:
           selected_data = building_dist[selected_buildings]

           fig_pie, ax_pie = plt.subplots()
           ax_pie.pie(
           selected_data,
           labels=selected_data.index,
           autopct='%1.1f%%',
           startangle=90
            )
           ax_pie.set_title("Energy Distribution (Selected Buildings)")
           st.pyplot(fig_pie)
        
        else: 
            st.info("Please select at least one building.")



        # Smart Insight
        highest_building = building_dist.idxmax()

        st.subheader("💡 Insight")

        st.write(
            f"On {selected_date}, the highest energy consumption was observed in **{highest_building}**."
        )


   