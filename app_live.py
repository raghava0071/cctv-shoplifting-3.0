import streamlit as st
import pandas as pd
import os
import glob

def main():
    st.title("Live Alerts Dashboard")

    # Check if alerts.csv exists
    alerts_csv = "output/alerts.csv"
    if os.path.exists(alerts_csv):
        # Read the CSV file
        df = pd.read_csv(alerts_csv)
        st.write("### Alerts Table")
        st.dataframe(df)

        # Auto-refresh every 5 seconds
        st.experimental_rerun()

        # Show the most recent alert clip if it exists
        if not df.empty:
            latest_alert = df.iloc[-1]
            clip_pattern = f"output/alert_clip_{latest_alert['track_id']}_*.mp4"
            clip_files = glob.glob(clip_pattern)
            if clip_files:
                st.write("### Latest Alert Clip")
                st.video(clip_files[0])
    else:
        st.write("No alerts yet")

if __name__ == "__main__":
    main()
