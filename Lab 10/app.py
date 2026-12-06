# Lab 10 - K-Armed Bandit (Streamlit app)
# Run with:  streamlit run Sanjay_R_A_555_AML_Lab10_app.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Lab 10 - K-Armed Bandit", layout="wide")
st.title("Lab 10: 10-Armed Bandit - Greedy vs epsilon-greedy")
st.write("True values q*(a) ~ N(0,1). Reward ~ N(q*(a), 1). Sample-average update: Q = Q + (1/N)(R - Q).")


# ---------------- environment ----------------
class KArmedBandit:
    def __init__(self, k=10):
        self.k = k
        self.q_true = np.random.randn(k)

    def pull(self, action):
        return np.random.randn() + self.q_true[action]

    def optimal_action(self):
        return np.argmax(self.q_true)


# ---------------- sidebar ----------------
st.sidebar.header("Settings")
K = st.sidebar.slider("Number of arms", 2, 20, 10)
STEPS = st.sidebar.slider("Steps per run", 100, 3000, 1000, step=100)
RUNS = st.sidebar.slider("Number of bandit problems (runs)", 50, 2000, 500, step=50)
seed = st.sidebar.number_input("Random seed", value=0, step=1)
eps_text = st.sidebar.text_input("Epsilon values (comma separated)", "0, 0.01, 0.1")
st.sidebar.caption("Use 2000 runs and 1000 steps to match the lab question (takes about 1 minute).")

# ---------------- demo of one bandit ----------------
st.header("1. One bandit problem")
np.random.seed(int(seed))
demo = KArmedBandit(K)
fig0 = plt.figure(figsize=(7, 3))
plt.bar(range(K), demo.q_true)
plt.xlabel('Arm')
plt.ylabel('True value q*(a)')
plt.title('Optimal arm = ' + str(demo.optimal_action()))
st.pyplot(fig0)

samples = np.zeros((500, K))
for i in range(500):
    for a in range(K):
        samples[i, a] = demo.pull(a)
fig_vi = plt.figure(figsize=(9, 4))
sns.violinplot(data=samples, inner=None, color='lightblue')
plt.scatter(range(K), demo.q_true, color='red', zorder=3, label='True value q*(a)')
plt.axhline(0, color='gray', linestyle='--')
plt.xlabel('Arm')
plt.ylabel('Reward')
plt.title('Reward distribution of every arm (noise is as big as the gaps between arms)')
plt.legend()
st.pyplot(fig_vi)

# ---------------- experiment ----------------
st.header("2. Run the experiment")
if st.button("Run experiment"):
    epsilons = [float(x) for x in eps_text.split(",")]
    np.random.seed(int(seed))

    avg_reward = {}
    pct_optimal = {}
    run_frac = {}
    rank_pulls = {}
    last_Q = {}
    last_true = {}
    progress = st.progress(0.0)

    for i, eps in enumerate(epsilons):
        reward_sum = np.zeros(STEPS)
        optimal_sum = np.zeros(STEPS)
        run_frac[eps] = []
        rank_pulls[eps] = np.zeros(K)

        for run in range(RUNS):
            bandit = KArmedBandit(K)
            best_arm = bandit.optimal_action()
            Q = np.zeros(K)
            N = np.zeros(K)
            run_optimal = 0

            for t in range(STEPS):
                if np.random.rand() < eps:
                    action = np.random.randint(K)
                else:
                    best_arms = np.flatnonzero(Q == Q.max())
                    action = np.random.choice(best_arms)

                reward = bandit.pull(action)
                N[action] += 1
                Q[action] = Q[action] + (1 / N[action]) * (reward - Q[action])

                reward_sum[t] += reward
                if action == best_arm:
                    optimal_sum[t] += 1
                    run_optimal += 1

            run_frac[eps].append(100 * run_optimal / STEPS)
            order = np.argsort(bandit.q_true)[::-1]
            rank_pulls[eps] += N[order]
            last_Q[eps] = Q.copy()
            last_true[eps] = bandit.q_true.copy()

        avg_reward[eps] = reward_sum / RUNS
        pct_optimal[eps] = 100 * optimal_sum / RUNS
        progress.progress((i + 1) / len(epsilons))

    st.session_state['avg_reward'] = avg_reward
    st.session_state['pct_optimal'] = pct_optimal
    st.session_state['epsilons'] = epsilons
    st.session_state['K'] = K
    st.session_state['run_frac'] = run_frac
    st.session_state['rank_pulls'] = rank_pulls
    st.session_state['last_Q'] = last_Q
    st.session_state['last_true'] = last_true
    st.session_state['RUNS'] = RUNS

# ---------------- results ----------------
if 'avg_reward' in st.session_state:
    avg_reward = st.session_state['avg_reward']
    pct_optimal = st.session_state['pct_optimal']
    epsilons = st.session_state['epsilons']
    k_used = st.session_state['K']
    run_frac = st.session_state['run_frac']
    rank_pulls = st.session_state['rank_pulls']
    last_Q = st.session_state['last_Q']
    last_true = st.session_state['last_true']
    runs_used = st.session_state['RUNS']

    st.header("3. Plots")
    fig1 = plt.figure(figsize=(9, 4))
    for eps in epsilons:
        plt.plot(avg_reward[eps], label='eps = ' + str(eps))
    plt.xlabel('Time steps')
    plt.ylabel('Average reward')
    plt.title('Average reward vs time steps')
    plt.legend()
    plt.grid(True)
    st.pyplot(fig1)

    fig2 = plt.figure(figsize=(9, 4))
    for eps in epsilons:
        plt.plot(pct_optimal[eps], label='eps = ' + str(eps))
    plt.xlabel('Time steps')
    plt.ylabel('% Optimal action')
    plt.title('% Optimal action vs time steps')
    plt.legend()
    plt.grid(True)
    st.pyplot(fig2)


    st.header("3b. Interactive plots (hover, zoom, click the legend)")
    fig_i1 = go.Figure()
    for eps in epsilons:
        fig_i1.add_trace(go.Scatter(y=avg_reward[eps], mode='lines', name='eps = ' + str(eps)))
    fig_i1.update_layout(title='Average reward vs time steps', xaxis_title='Time steps', yaxis_title='Average reward')
    st.plotly_chart(fig_i1)

    fig_i2 = go.Figure()
    for eps in epsilons:
        fig_i2.add_trace(go.Scatter(y=pct_optimal[eps], mode='lines', name='eps = ' + str(eps)))
    fig_i2.update_layout(title='% Optimal action vs time steps', xaxis_title='Time steps', yaxis_title='% Optimal action')
    st.plotly_chart(fig_i2)

    st.header("3c. More graphs")
    fig_cum = plt.figure(figsize=(9, 4))
    for eps in epsilons:
        plt.plot(np.cumsum(avg_reward[eps]), label='eps = ' + str(eps))
    plt.xlabel('Time steps')
    plt.ylabel('Cumulative average reward')
    plt.title('Cumulative reward')
    plt.legend()
    plt.grid(True)
    st.pyplot(fig_cum)

    fig_hist = plt.figure(figsize=(9, 4))
    for eps in epsilons:
        sns.histplot(run_frac[eps], bins=20, stat='percent', element='step', alpha=0.3, label='eps = ' + str(eps))
    plt.xlabel('% of steps spent on the optimal arm (one value per run)')
    plt.ylabel('Percent of runs')
    plt.title('Distribution over runs - greedy is split: stuck (left) or lucky (right)')
    plt.legend()
    st.pyplot(fig_hist)

    rank_df = pd.DataFrame({'eps = ' + str(eps): rank_pulls[eps] / runs_used for eps in epsilons})
    rank_df.index = range(1, k_used + 1)
    fig_rank = plt.figure(figsize=(9, 4))
    sns.heatmap(rank_df.T, annot=True, fmt='.0f', cmap='Blues')
    plt.xlabel('Arm rank by true value (1 = best)')
    plt.title('Average pulls per run for each arm')
    st.pyplot(fig_rank)

    fig_q = plt.figure(figsize=(5 * len(epsilons), 4))
    for i, eps in enumerate(epsilons):
        plt.subplot(1, len(epsilons), i + 1)
        plt.bar(np.arange(k_used) - 0.2, last_true[eps], width=0.4, label='True q*(a)')
        plt.bar(np.arange(k_used) + 0.2, last_Q[eps], width=0.4, label='Estimate Q(a)')
        plt.xlabel('Arm')
        plt.title('eps = ' + str(eps) + ' (last run)')
        plt.legend()
    plt.tight_layout()
    st.pyplot(fig_q)

    st.header("4. Numbers")
    rows = []
    for eps in epsilons:
        rows.append({
            'epsilon': eps,
            'Avg reward (first 100)': round(avg_reward[eps][:100].mean(), 3),
            'Avg reward (last 100)': round(avg_reward[eps][-100:].mean(), 3),
            '% optimal (first 100)': round(pct_optimal[eps][:100].mean(), 1),
            '% optimal (last 100)': round(pct_optimal[eps][-100:].mean(), 1),
            'Asymptotic % optimal': str(round(100 * ((1 - eps) + eps / k_used), 1)) if eps > 0 else 'stuck (no exploration)',
        })
    st.dataframe(rows)

st.header("5. Analysis")
st.subheader("Why does the greedy agent get stuck?")
st.write("""
All Q values start at 0. After the first pull the arm that gave a positive reward has the biggest Q,
so greedy keeps pulling it forever. It never explores, so it never finds a better arm.
Its curves rise quickly and then go flat at a low level (about one third of runs find the best arm).
""")
st.subheader("Why does epsilon = 0.01 start slower than 0.1 but do better in the long run?")
st.write("""
- Start: epsilon = 0.1 explores 10% of the time, so it finds the good arm sooner. epsilon = 0.01 explores only 1%, so it learns slowly.
- Long run: epsilon = 0.1 keeps wasting 10% of pulls on random arms forever, so it is limited to about 91% optimal
  [(1 - 0.1) + 0.1/10]. epsilon = 0.01 wastes only 1%, so it can reach about 99.1% [(1 - 0.01) + 0.01/10].
- With only 1000 steps epsilon = 0.01 has not overtaken yet. Try more steps and more runs to see the crossover
  (average reward crosses at roughly 2000-3000 steps).
- Greedy: no asymptote improvement - it stays stuck at about 33-40% optimal.
""")
