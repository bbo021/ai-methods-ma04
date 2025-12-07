import numpy as np
# Series [Vikings, Breaking Bad, The Sopranos, Westworld, Game of Thrones, The Witcher, Skam, Les bureau]

user1 = [5, 5, np.nan, 3, 4, np.nan, np.nan, np.nan]
user2 = [4, 3, 3, 4, 5, 2, 3, 3]
user3 = [1, 3, 3, 2, 2, 3, 4, 1]
user4 = [np.nan, 3, np.nan, np.nan, np.nan, 5, np.nan, np.nan]
user5 = [3, 4, np.nan, 4, 5, 5, 1, np.nan]
user6 = [4, 5, 2, 5, 3, 2, 2, 3]
user7 = [1, 1, np.nan, np.nan, 2, 1, np.nan, np.nan]
users = np.array([user1, user2, user3, user4, user5, user6, user7])

active_user = np.array([3, 2, 3, np.nan, 4, 1, np.nan, 5])

def calc_mean_vote(user):
    count_user_votes = 0
    total_vote = 0
    for element in user:
        if not np.isnan(element):
            total_vote += element
            count_user_votes += 1
    
    return total_vote / count_user_votes

def calc_variance_user(user, mean_vote):
    return user - mean_vote

def calc_mean_vote_all(users):
    votes_mean = []

    for user in users:
        votes_mean.append(calc_mean_vote(user))

    return np.array(votes_mean)


def calc_variance_all(users, users_mean_vote):
    variances_all = []

    for index, user in enumerate(users):
        variances_all.append(calc_variance_user(user, users_mean_vote[index]))
        
    return np.array(variances_all)

# Other users calcs
users_mean_vote = calc_mean_vote_all(users)
users_variance = calc_variance_all(users, users_mean_vote)

# Active user calcs
active_user_mean = calc_mean_vote(active_user)
active_user_variance = calc_variance_user(active_user, active_user_mean)

#print(users_mean_vote)
#print(users_variance)

def calc_corrcoef(active_user_variance, users_variance):
    correlations = []
    for user_variance in users_variance:
        tmp_active, tmp_user = [], []

        for i in range(len(active_user_variance)):
            if not np.isnan(user_variance[i]) and not np.isnan(active_user_variance[i]):
                tmp_active.append(active_user_variance[i])
                tmp_user.append(user_variance[i])

        correlation_matrix = np.corrcoef(np.array(tmp_active), np.array(tmp_user))
        correlation = correlation_matrix[0][1]
        correlations.append(correlation)

    return np.array(correlations)


# Params
correlations = calc_corrcoef(active_user_variance, users_variance)
kappa = 1
j_index_0 = 3 # Westworld
j_index_1 = 6 # Skam
indices = [j_index_0, j_index_1]

def calc_predicted_vote_active_user(active_user_mean, users_variance, correlations, indices, kappa):
    predicted_active_user_vote = []
    for j in indices:
        sum_correlation_variance = 0
        for i in range(len(users_variance)):
            if not np.isnan(users_variance[i][j]):
                sum_correlation_variance += users_variance[i][j] * correlations[i]

        predicted_active_user_vote.append(active_user_mean + kappa * sum_correlation_variance)

    return np.array(predicted_active_user_vote)

predicted_votes_active_user = calc_predicted_vote_active_user(active_user_mean, users_variance, correlations, indices, kappa)

print(predicted_votes_active_user)