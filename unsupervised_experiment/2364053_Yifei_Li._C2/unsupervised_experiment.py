import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, Normalizer
from cluster_functions import kmeans_clustering, gmm_clustering, hierarchical_clustering
#from evaluate import  evaluate_clustering
# Load Data
file_path = "C:/Users/w/PycharmProjects/PythonProject6/training_set.xlsx"
data = pd.read_excel(file_path)
feature_matrix = data.iloc[:,1:]
# Scale Data
scaler_1 = StandardScaler()
scaler_2 = MinMaxScaler()
scaler_3 = Normalizer()
sd_feature_1 = scaler_1.fit_transform(feature_matrix)
sd_feature_2 = scaler_2.fit_transform(feature_matrix)
sd_feature_3 = scaler_3.fit_transform(feature_matrix)

# Initialise Result Matrix
ratio = np.zeros((3,3))
# Initialise Data
sd_feature = [sd_feature_1,sd_feature_2,sd_feature_3]
# Experiment on
for i, feature in enumerate(sd_feature):
    ratio[i, 0], _ = kmeans_clustering(feature, n_attempt=1)
    ratio[i, 1], _ = gmm_clustering(feature, n_attempt=1)
    ratio[i, 2], _ = hierarchical_clustering(feature, fc_method='ward')
 # Store results in a dataframe
row_names = ['Standard', 'Range', 'Normaliise']
df = pd.DataFrame(ratio, index=row_names, columns=['k-means', 'GMM', 'Hierarchical'])
# Set display format
pd.set_option('display.float_format', '{:.2f}'.format)
# Display Results
print(df)

# The second experiment
ratio1_km, _ = kmeans_clustering(sd_feature_3,n_attempt = 1)
ratio2_km, _ = kmeans_clustering(sd_feature_3,n_attempt = 10)

ratio1_gmm, _ = gmm_clustering(sd_feature_3,n_attempt = 1)
ratio2_gmm, _ = gmm_clustering(sd_feature_3,n_attempt = 10)

ratio1_hc, _ = hierarchical_clustering(sd_feature_3,fc_method = 'ward')
ratio2_hc, _ = hierarchical_clustering(sd_feature_3,fc_method = 'single')

print(f'for k-means, n_init=1: {ratio1_km:.2f}, n_init=10: {ratio2_km:.2f}')
print(f'for GMM, n_init=1: {ratio1_gmm:.2f}, n_init=10: {ratio2_gmm:.2f}')
print(f'for Hierarchical Clustering, ward: {ratio1_hc:.2f}, single: {ratio2_hc:.2f}')

ratio1_km, label_km = kmeans_clustering(sd_feature_3,n_attempt = 1)
ratio2_gmm, label_gmm = gmm_clustering(sd_feature_3,n_attempt = 10)
ratio2_hc, label_hc = hierarchical_clustering(sd_feature_3,fc_method = 'single')

#evaluate_clustering(sd_feature_3, label_km)
#valuate_clustering(sd_feature_3, label_gmm)
#evaluate_clustering(sd_feature_3, label_hc)