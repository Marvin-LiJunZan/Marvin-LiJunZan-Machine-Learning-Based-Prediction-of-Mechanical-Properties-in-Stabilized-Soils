import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot  as plt 
from scipy import stats
import sys 
import os 
from matplotlib.font_manager  import FontProperties 
from matplotlib.colors  import LinearSegmentedColormap 
import matplotlib as mpl 
 
# Directly specify project root directory path 
project_root = r"C:\JunzanLi_project\Stabilized Soils" 
sys.path.append(project_root)  
from feature_engineering.data_loader  import DataLoader 
 
def analyze_correlations(data_loader): 
    """ 
    Analyze and visualize correlations between features 
    Parameters: 
    data_loader: DataLoader object containing the data 
    """ 
    # Set LaTeX temporary directory 
    mpl.rcParams['text.latex.preamble']  = r'\usepackage{{amsmath}}' 
 
    # Basic style settings 
    plt.rcParams['axes.grid']  = True 
    plt.rcParams['grid.alpha']  = 0.3 
    plt.rcParams['grid.color']  = '#cccccc' 
 
    # Font and LaTeX settings 
    # Before modification
    plt.rcParams['text.usetex'] = True
    
    # After modification
    plt.rcParams['text.usetex'] = False  # Disable external LaTeX
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['mathtext.fontset'] = 'cm'  # Use Computer Modern font
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['axes.unicode_minus']  = False 
    plt.rcParams['font.size']  = 14
    plt.rcParams['axes.labelsize']  = 14
    plt.rcParams['axes.titlesize']  = 14
    plt.rcParams['xtick.labelsize']  = 14 
    plt.rcParams['ytick.labelsize']  = 14 
    plt.rcParams['figure.dpi']  = 600 
    plt.rcParams['savefig.dpi']  = 600 
 
    # Custom colormap 
    colors = ['#1a4a80', 'white', '#e6b000']  # Deep blue -> White -> Deep yellow 
    custom_cmap = LinearSegmentedColormap.from_list('custom',  colors, N=256) 
 
    # Load data 
    X, y = data_loader.load_data(shuffle=False)  
    feature_names = data_loader.get_feature_names()  
 
    # Define label mappings with simpler LaTeX formatting 
    raw_to_latex = { 
        'ωL/%': r'$\omega_L$', 
        'PI': r'PI', 
        'wc (%)': r'$\omega_c$', 
        'ρdg·cm - 3': r'$\rho_d$', 
        'wc/C': r'$\omega_c/C$', 
        'OPC(Mpa)': r'OPC', 
        'CC%': r'CC', 
        'OPC%': r'$n_{{OPC}}$', 
        'GGBS(%)': r'GGBS', 
        'FA(%)': r'FA', 
        'Na2SiO3 (%)': r'Na$_2$SiO$_3$', 
        'GBFS(%)': r'GBFS', 
        'NaOH(%)': r'NaOH', 
        'day': r'Day', 
        'UCS(MPa)': r'UCS' 
    } 
 
    # Replace feature names with LaTeX formatted labels 
    new_feature_names = [] 
    for name in feature_names: 
        new_feature_names.append(raw_to_latex.get(name,  name)) 
 
    # Create DataFrame 
    features = pd.DataFrame(X, columns=new_feature_names) 
    target = pd.DataFrame(y, columns=[raw_to_latex['UCS(MPa)']]) 
 
    # Merge features and target variable 
    data = pd.concat([features,  target], axis=1) 
 
    # Calculate Spearman correlation matrix 
    spearman_corr = data.corr(method='spearman')  
 
    # Calculate p-values matrix 
    p_values = pd.DataFrame(np.zeros_like(spearman_corr),  
                            columns=spearman_corr.columns,  
                            index=spearman_corr.index)  
 
    for i in range(len(p_values.columns)):  
        for j in range(len(p_values.index)):  
            if i != j: 
                _, p_val = stats.spearmanr(data.iloc[:,  i], data.iloc[:,  j]) 
                p_values.iloc[i,  j] = p_val 
 
    # Create figure 
    fig, ax = plt.subplots(figsize=(10,  8)) 
 
    # Create mask matrices 
    mask_upper = np.zeros_like(spearman_corr,  dtype=bool) 
    mask_upper[np.tril_indices_from(mask_upper)] = True 
 
    mask_lower = np.zeros_like(spearman_corr,  dtype=bool) 
    mask_lower[np.triu_indices_from(mask_lower)] = True 
 
    # Plot upper triangle 
    heatmap = sns.heatmap(spearman_corr,  
                          mask=mask_upper, 
                          cmap=custom_cmap, 
                          center=0, 
                          vmin=-1, 
                          vmax=1, 
                          square=True, 
                          annot=False,  # Don't show correlation coefficients in heatmap 
                          fmt='.2f', 
                          cbar_kws={'label': 'Correlation Coefficient'}, 
                          linewidths=0.5, 
                          linecolor='white') 
 
    # Add correlation coefficients and significance markers 
    for i in range(len(spearman_corr.index)):  
        for j in range(len(spearman_corr.columns)):  
            if j > i:  # Only for upper triangle 
                # Add correlation coefficient 
                corr = spearman_corr.iloc[i,  j] 
                ax.text(j  + 0.5, i + 0.7, f'{corr:.2f}', 
                        ha='center', va='center', 
                        color='black', fontsize=10) 
 
                # Add significance marker above 
                p_value = p_values.iloc[i,  j] 
                if p_value < 0.001: 
                    marker = '$^{{***}}$' 
                elif p_value < 0.01: 
                    marker = '$^{{**}}$' 
                elif p_value < 0.05: 
                    marker = '$^{{*}}$' 
            else:
                marker = '' 
 
            if marker: 
                ax.text(j  + 0.5, i + 0.35, marker, 
                        ha='center', va='center', 
                        color='black', fontsize=10) 
 
    # Plot lower triangle 
    for i in range(len(spearman_corr.index)):  
        for j in range(len(spearman_corr.columns)):  
            if i > j:  # Only for lower triangle 
                corr = abs(spearman_corr.iloc[i,  j]) 
                if corr > 0: 
                    size = 0.2 + 0.6 * corr 
                    if spearman_corr.iloc[i,  j] > 0: 
                        color = '#e6b000'  # Deep yellow 
                    else: 
                        color = '#1a4a80'  # Deep blue 
                    rect = plt.Rectangle( 
                        (j + 0.5 - size/2, i + 0.5 - size/2), 
                        size, size, 
                        facecolor=color, 
                        edgecolor='white', 
                        linewidth=0.5 
                    ) 
                    ax.add_patch(rect)  
 
    # Set tick labels rotation and alignment 
    plt.xticks(rotation=45,  ha='right') 
    plt.yticks(rotation=0)  
 
    # Add title 
    plt.title('Spearman  Correlation Matrix', pad=20) 
 
    # Get colorbar position for alignment 
    cbar = heatmap.collections[0].colorbar  
    cbar_pos = cbar.ax.get_position()  
 
    # Add significance level note aligned with colorbar 
    plt.figtext(cbar_pos.x1,  0.95, 
                '$^{{*}}p < 0.05,\ ^{{**}}p < 0.01,\ ^{{***}}p < 0.001$', 
                ha='right', va='top', 
                fontsize=10) 
 
    # Adjust layout 
    plt.tight_layout()  
 
    # Save figure
    save_path = os.path.join('feature_engineering', 'correlation_analysis', 'correlation_analysis.tiff')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path,
                dpi=300,
                format='tiff',
                bbox_inches='tight',
                facecolor='white',
                edgecolor='none',
                pil_kwargs={'compression': 'tiff_lzw'})
    plt.close()
    
    return spearman_corr 

if __name__ == "__main__":
    # Create DataLoader instance 
    data_loader = DataLoader() 
 
    # Run analysis 
    spearman_corr = analyze_correlations(data_loader)
 