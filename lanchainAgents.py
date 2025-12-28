import streamlit as st
import pandas as pd
import os
import matplotlib.pyplot as plt # <-- NEEDED FOR PLOTTING SUPPORT
from dotenv import load_dotenv
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_openai import ChatOpenAI

# 1. Load Environment Variables
load_dotenv()

# Check if key exists
if not os.getenv("OPENAI_API_KEY"):
    st.error("Error: OPENAI_API_KEY not found. Please check your .env file.")
    st.stop()

# Define a constant filename for temporary plots
PLOT_FILENAME = "temp_plot.png" # <-- CHANGED: Define standard plot name

# 2. Page Configuration
st.set_page_config(page_title="AI Data Analyst", layout="wide")
st.title("AI Data Analyst")

# 3. Sidebar
with st.sidebar:
    st.header("Configuration")
    model_choice = st.selectbox("Choose Model", ["gpt-3.5-turbo", "gpt-4"], index=1) # Default to GPT-4 for better plotting code
    
    st.markdown("---")
    st.write("### Sample Questions:")
    st.code("How many passengers survived?")
    st.code("Plot a bar chart of survival count by class.") # <-- CHANGED: Added plotting example
    st.code("Create a histogram of passenger ages.")

    # Add a button to clear history
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        # Also clear any lingering plots
        if os.path.exists(PLOT_FILENAME):
            os.remove(PLOT_FILENAME)
        st.rerun()

# 4. File Uploader
uploaded_file = st.file_uploader("Upload your Dataset", type=["csv", "xlsx"])

# 5. Main Logic
if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        with st.expander("Preview Data"):
            st.dataframe(df.head())
            st.write(f"**Shape:** {df.shape}")
    except Exception as e:
        st.error(f"Error loading CSV: {e}")
        st.stop()

    # Initialize LLM & Agent
    try:
        llm = ChatOpenAI(temperature=0, model_name=model_choice)

        # <-- CHANGED: We add a specific instruction to the agent about plotting
        # This tells the agent HOW to handle plot requests so Streamlit can find them.
        plotting_instructions = f"""
        If asked to create a plot, chart, or graph:
        1. You MUST use matplotlib or seaborn.
        2. You MUST save the plot to a file named '{PLOT_FILENAME}'.
        3. Do not use plt.show().
        4. The final response should just be "Plot generated successfully."
        """

        agent = create_pandas_dataframe_agent(
            llm,
            df,
            verbose=True,
            agent_type='openai-tools',
            allow_dangerous_code=True,
            prefix=plotting_instructions # <-- Inject instructions here
        )
        
        # 6. Chat Interface
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Display previous history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                # If the message content is a path to our plot file, display image
                if message["content"] == PLOT_FILENAME and os.path.exists(PLOT_FILENAME):
                     st.image(PLOT_FILENAME)
                # Otherwise display text
                else:
                     st.markdown(message["content"])


        if prompt := st.chat_input("Ask a question (e.g., 'Plot age distribution')"):
            # Add user message to history
            st.chat_message("user").markdown(prompt)
            st.session_state.messages.append({"role": "user", "content": prompt})

            with st.chat_message("assistant"):
                with st.spinner("Thinking & Coding..."):
                    # 1. CLEANUP: Before running, remove old plots so we don't show stale data
                    if os.path.exists(PLOT_FILENAME):
                        os.remove(PLOT_FILENAME)
                        plt.clf() # Clear matplotlib figure history

                    try:
                        # 2. RUN AGENT
                        response = agent.invoke(prompt)
                        output_text = response['output']

                        # 3. CHECK FOR PLOT: Did the agent generate the file we asked for?
                        if os.path.exists(PLOT_FILENAME):
                            # Display the image
                            st.image(PLOT_FILENAME, caption="Generated Plot")
                            # Add image identifier to history instead of text
                            st.session_state.messages.append({"role": "assistant", "content": PLOT_FILENAME})
                        else:
                            # Display text response normaly
                            st.markdown(output_text)
                            st.session_state.messages.append({"role": "assistant", "content": output_text})
                    
                    except Exception as e:
                        st.error(f"An error occurred: {e}")

    except Exception as e:
        st.error(f"Failed to initialize agent: {e}")

else:
    st.info("Please upload a CSV file to get started.")