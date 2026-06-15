import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import psycopg2
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page Config
st.set_page_config(
    page_title="Customer Shopping Behaviour Analysis",
    layout="wide"
)

# Session State
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False

if 'users' not in st.session_state:
    st.session_state.users = {}

# PostgreSQL Connection
conn = psycopg2.connect(
    host='localhost',
    database='customer_behavior',
    user='postgres',
    password='system',
    port='5432'
)

# Load Dataset
query = "SELECT * FROM customer"

df = pd.read_sql(query, conn)

# Sidebar Menu
menu = st.sidebar.selectbox(
    "Menu",
    ["Register", "Login"]
)

# Register Page
if menu == "Register":

    st.title("📝 Register Page")

    name = st.text_input("Enter Name")

    username = st.text_input("Enter Username")

    email = st.text_input("Enter Email")

    password = st.text_input(
        "Enter Password",
        type="password"
    )

    if st.button("Register"):

        st.session_state.users[username] = password

        st.success("Registration Successful")

# Login Page
elif menu == "Login":

    st.title("🔐 Login Page")

    username = st.text_input("Enter Username")

    password = st.text_input(
        "Enter Password",
        type="password"
    )

    if st.button("Login"):

        if (
            username in st.session_state.users
            and
            st.session_state.users[username]
            == password
        ):

            st.session_state.logged_in = True

            st.success("Login Successful")

        else:

            st.error("Invalid Username or Password")

# Dashboard After Login
if st.session_state.logged_in:

    st.sidebar.title("Dashboard Menu")

    dashboard_menu = st.sidebar.radio(
        "Select Option",
        [
            "Dashboard",
            "Customer Analysis",
            "Recommendation System"
        ]
    )

    # Dashboard
    if dashboard_menu == "Dashboard":

        st.title(
            "🛒 Customer Shopping Behaviour Dashboard"
        )

        total_sales = df[
            'purchase_amount'
        ].sum()

        total_customers = df[
            'customer_id'
        ].nunique()

        avg_purchase = round(
            df['purchase_amount'].mean(),
            2
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Sales",
            total_sales
        )

        col2.metric(
            "Total Customers",
            total_customers
        )

        col3.metric(
            "Average Purchase",
            avg_purchase
        )

        # Category Wise Sales
        st.subheader(
            "Category Wise Sales"
        )

        category_sales = df.groupby(
            'category'
        )['purchase_amount'].sum()

        fig, ax = plt.subplots(
            figsize=(8,5)
        )

        category_sales.plot(
            kind='bar',
            ax=ax
        )

        plt.xlabel("Category")

        plt.ylabel("Purchase Amount")

        plt.title(
            "Category Wise Sales"
        )

        st.pyplot(fig)

        # Gender Wise Shopping
        st.subheader(
            "Gender Wise Shopping"
        )

        gender_sales = df.groupby(
            'gender'
        )['purchase_amount'].sum()

        fig2, ax2 = plt.subplots(
            figsize=(6,6)
        )

        ax2.pie(
            gender_sales,
            labels=gender_sales.index,
            autopct='%1.1f%%'
        )

        plt.title(
            "Gender Wise Shopping"
        )

        st.pyplot(fig2)

        # Season Wise Purchases
        st.subheader(
            "Season Wise Purchases"
        )

        season_sales = df.groupby(
            'season'
        )['purchase_amount'].sum()

        fig3, ax3 = plt.subplots(
            figsize=(7,5)
        )

        season_sales.plot(
            kind='bar',
            ax=ax3
        )

        plt.xlabel("Season")

        plt.ylabel("Purchase Amount")

        plt.title(
            "Season Wise Purchases"
        )

        st.pyplot(fig3)

        # Heatmap
        st.subheader(
            "Correlation Heatmap"
        )

        corr = df[[
            'age',
            'purchase_amount',
            'review_rating',
            'previous_purchases',
            'purchase_frequency_days'
        ]].corr()

        fig4, ax4 = plt.subplots(
            figsize=(8,6)
        )

        sns.heatmap(
            corr,
            annot=True,
            cmap='coolwarm',
            ax=ax4
        )

        plt.title(
            "Correlation Heatmap"
        )

        st.pyplot(fig4)

    # Customer Analysis
    elif dashboard_menu == "Customer Analysis":

        st.title(
            "👥 Customer Analysis"
        )

        # Age Distribution
        st.subheader(
            "Age Group Analysis"
        )

        fig5, ax5 = plt.subplots(
            figsize=(8,5)
        )

        sns.histplot(
            df['age'],
            bins=10,
            kde=True,
            ax=ax5
        )

        plt.xlabel("Age")

        plt.ylabel(
            "Customer Count"
        )

        plt.title(
            "Age Group Analysis"
        )

        st.pyplot(fig5)

        # Payment Method
        st.subheader(
            "Payment Method Distribution"
        )

        payment_data = df.groupby(
            'payment_method'
        )['purchase_amount'].sum()

        fig6, ax6 = plt.subplots(
            figsize=(7,7)
        )

        ax6.pie(
            payment_data,
            labels=payment_data.index,
            autopct='%1.1f%%'
        )

        plt.title(
            "Payment Method Distribution"
        )

        st.pyplot(fig6)

        # Top Purchased Items
        st.subheader(
            "Top Purchased Items"
        )

        top_items = df.groupby(
            'item_purchased'
        )['purchase_amount'].sum(
        ).sort_values(
            ascending=False
        ).head(10)

        fig7, ax7 = plt.subplots(
            figsize=(10,5)
        )

        top_items.plot(
            kind='bar',
            ax=ax7
        )

        plt.xlabel("Items")

        plt.ylabel(
            "Purchase Amount"
        )

        plt.title(
            "Top Purchased Items"
        )

        st.pyplot(fig7)

    # Recommendation System
    elif dashboard_menu == "Recommendation System":

        st.title(
            "🤖 Product Recommendation System"
        )

        features = (
            df['category'] + ' ' +
            df['season'] + ' ' +
            df['payment_method']
        )

        cv = CountVectorizer()

        matrix = cv.fit_transform(
            features
        )

        similarity = cosine_similarity(
            matrix
        )

        product_name = st.text_input(
            "Enter Product Name"
        )

        def recommend(product):

            if product not in df[
                'item_purchased'
            ].values:
                return []

            idx = df[
                df['item_purchased']
                == product
            ].index[0]

            scores = list(
                enumerate(similarity[idx])
            )

            sorted_scores = sorted(
                scores,
                key=lambda x: x[1],
                reverse=True
            )

            recommended = []

            for i in sorted_scores[1:6]:

                recommended.append(
                    df.iloc[i[0]][
                        'item_purchased'
                    ]
                )

            return recommended

        if st.button("Recommend"):

            result = recommend(
                product_name
            )

            if result:

                st.success(
                    "Recommended Products"
                )

                for item in result:

                    st.write("✅", item)

            else:

                st.error(
                    "Product Not Found"
                )