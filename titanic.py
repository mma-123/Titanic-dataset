#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#pip install pandas seaborn matplotlip gradio ollama 


# In[14]:


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

#Load Titanic Dataset

url = r"C:\Users\smak_\Desktop\NareshITechnologies\EDA-Aug25th\inclass -work\EDA-Sep2nd\titanic_ dataset_final.csv"
df = pd.read_csv(url)
df


# In[17]:


#Display the dataset info
print(df.describe()) # descriptive statistics 


# In[20]:


# Survival Rate Visualization
sns.countplot(x = 'Survived' , data = df)
plt.title("Survival COunt")
plt.show()


# In[30]:


# !pip install ollama
# import ollama

# def generate_insights(df_summary):
#     prompt = f"Analyze the dataset summary and provide insights:\n\n{df_summary}"
#     response = ollama.chat(model = "mistral", message = [{"role": "user", "content": prompt}])
#     return response['message']['content']

# # Generate AI Insights
# summary = df.describe().to_string()
# insights = generate_insights(summary)
# print("\n AI-Generated Insights: \n", insights)

#commented this out because it was throwing an error. Fixed the error below and reran the code again


# In[27]:


import sys
get_ipython().system('{sys.executable} -m pip install ollama')


# In[29]:


import ollama

def generate_insights(df_summary):
    prompt = f"Analyze the dataset summary and provide insights:\n\n{df_summary}"
    response = ollama.chat(model = "mistral", messages = [{"role": "user", "content": prompt}])
    return response['message']['content']

# Generate AI Insights
summary = df.describe().to_string()
insights = generate_insights(summary)
print("\n AI-Generated Insights: \n", insights)


# In[ ]:


# !pip install gradio

# !pip install --upgrade

import sys
print(sys.executable)  # shows the python used by this kernel
get_ipython().system('{sys.executable} -m pip install --upgrade pip')
get_ipython().system('{sys.executable} -m pip install --upgrade gradio pandas')


# import gradio as gr # for the frontend

# def eda_analysis(file):
#     df = pd.read_csv(file.name)
#     summary = df.describe().tostring()
#     insights = generates_insights(summary)
#     return insights
# # Create Web Interface
# demo = gr.Interface(fn=eda_analysis, inputs="file", outputs="text", title="AI-Generated EDA")

# #Launch App
# demo.launch(share=True)  # Use share=True for Google Colab

#Commented this out rerunning it in the below cell


# In[ ]:


import gradio as gr # for the frontend

def eda_analysis(file):
    df = pd.read_csv(file.name)
    summary = df.describe().to_string()
    insights = generate_insights(summary)
    return insights
# Create Web Interface
demo = gr.Interface(fn=eda_analysis, inputs="file", outputs="text", title="AI-Generated EDA with Mistral")

#Launch App
demo.launch(share=True)  # Use share=True for Google Colab

