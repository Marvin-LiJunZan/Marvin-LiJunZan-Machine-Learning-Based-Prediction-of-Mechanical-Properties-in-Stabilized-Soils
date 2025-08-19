import sys
import os
# Add project root directory to Python path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from feature_engineering.data_loader import DataLoader

# Set Chinese and English fonts
def get_font_properties():
    """Get font settings"""
    try:
        # Try to set Times New Roman + Microsoft YaHei
        font = FontProperties(fname=r"C:\Windows\Fonts\times.ttf")
        chinese_font = FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc")
    except:
        # If specified fonts are not found, use system default
        font = FontProperties(family='sans-serif')
        chinese_font = FontProperties(family='sans-serif')
    return font, chinese_font

# Get font settings
ROMAN_FONT, CHINESE_FONT = get_font_properties()

# Set global font and LaTeX
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 20  # Default font size
plt.rcParams['axes.labelsize'] = 22  # Axis label font size
plt.rcParams['xtick.labelsize'] = 20  # X-axis tick label font size
plt.rcParams['ytick.labelsize'] = 20  # Y-axis tick label font size
plt.rcParams['legend.fontsize'] = 20  # Legend font size
plt.rcParams['figure.dpi'] = 60
plt.rcParams['savefig.dpi'] = 60
plt.rcParams['text.usetex'] = False  # Disable external LaTeX
plt.rcParams['mathtext.fontset'] = 'cm'  # Use built-in Computer Modern font
plt.rcParams['text.latex.preamble'] = (
    r'\usepackage{siunitx}'
    r'\usepackage[utf8]{inputenc}'
    r'\usepackage{textgreek}'
    r'\usepackage{amsmath}'
)

# Define color constants
MAIN_COLOR = '#e6b000'  # Deep yellow
SUB_COLOR = '#1a4a80'   # Deep blue

def sanitize_filename(name):
    """
    Process filename, remove or replace unsafe characters
    """
    # Replace special characters
    name = name.replace('/', '_')
    name = name.replace('%', 'pct')
    name = name.replace('·', '_')
    name = name.replace('\\', '_')
    name = name.replace(' ', '_')
    name = name.replace('(', '_')
    name = name.replace(')', '_')
    # Keep only letters, numbers and underscores
    return ''.join(c for c in name if c.isalnum() or c == '_')

def format_variable_name(name):
    """
    Convert variable names to LaTeX format
    """
    # Define variable name mapping
    raw_to_latex = {
        'ωL/%': r'$\omega_L$',
        'PI': 'PI',
        'wc (%)': r'$\omega_c$',
        'ρdg·cm - 3': r'$\rho_d$',
        'wc/C': r'$\omega_c/C$',
        'OPC(Mpa)': 'OPC',
        'CC%': 'CC',
        'OPC%': r'$n\mathrm{(OPC)}$',
        'GGBS(%)': 'GGBS',
        'FA(%)': 'FA',
        'Na2SiO3 (%)': r'Na$_2$SiO$_3$',
        'GBFS(%)': 'GBFS',
        'NaOH(%)': 'NaOH',
        'day': 'Day',
        'UCS(MPa)': 'UCS'
    }
    return raw_to_latex.get(name, name)

def calculate_statistics(data_loader):
    """
    Calculate statistical indicators of the dataset
    """
    # Load data
    X, y = data_loader.load_data(shuffle=False)
    
    # Get feature names and target variable name
    feature_names = data_loader.get_feature_names()
    target_name = data_loader.get_target_name()
    
    # Merge features and target variable into one array
    all_data = np.column_stack((X, y))
    all_names = feature_names + [target_name]
    
    # Convert variable names to LaTeX format
    latex_names = [format_variable_name(name) for name in all_names]
    
    # Create result storage dictionary
    stats_dict = {
        'Unit': latex_names,
        'Average': [],
        'Minimum': [],
        'Median': [],
        'Maximum': [],
        'Standard deviation': []
    }
    
    # Calculate statistical indicators for each variable
    for i in range(all_data.shape[1]):
        column_data = all_data[:, i]
        stats_dict['Average'].append(round(np.mean(column_data), 3))
        stats_dict['Minimum'].append(round(np.min(column_data), 3))
        stats_dict['Median'].append(round(np.median(column_data), 3))
        stats_dict['Maximum'].append(round(np.max(column_data), 3))
        stats_dict['Standard deviation'].append(round(np.std(column_data), 3))
    
    # Create DataFrame and set style
    stats_df = pd.DataFrame(stats_dict)
    
    # Set display format for numeric columns to three decimal places
    for col in ['Average', 'Minimum', 'Median', 'Maximum', 'Standard deviation']:
        stats_df[col] = stats_df[col].apply(lambda x: '{:.3f}'.format(x))
    
    return stats_df

def save_histogram_data(data_loader, output_dir):
    """
    Save histogram data to Excel file
    """
    # Load data
    X, y = data_loader.load_data(shuffle=False)
    feature_names = data_loader.get_feature_names()
    target_name = data_loader.get_target_name()
    
    # Merge all data and names
    all_data = np.column_stack((X, y))
    all_names = feature_names + [target_name]
    
    # Create Excel writer
    excel_path = output_dir / 'histogram_data.xlsx'
    with pd.ExcelWriter(excel_path, engine='xlsxwriter') as writer:
        # Create a worksheet for each variable
        for i, name in enumerate(all_names):
            # Get data for current variable
            data = all_data[:, i]
            
            # Calculate histogram data
            hist, bins = np.histogram(data, bins=30)
            
            # Create DataFrame
            df = pd.DataFrame({
                'Bin Start': bins[:-1],
                'Bin End': bins[1:],
                'Frequency': hist
            })
            
            # Limit worksheet name to 31 characters (Excel limitation)
            sheet_name = sanitize_filename(name)[:31]
            
            # Write to Excel
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            
            # Get workbook and worksheet objects
            workbook = writer.book
            worksheet = writer.sheets[sheet_name]
            
            # Set cell format
            header_format = workbook.add_format({
                'font_name': 'Times New Roman',
                'font_size': 11,
                'bold': True,
                'align': 'center',
                'valign': 'vcenter'
            })
            
            cell_format = workbook.add_format({
                'font_name': 'Times New Roman',
                'font_size': 11,
                'align': 'center',
                'valign': 'vcenter',
                'num_format': '0.000'  # 设置数字格式为3位小数
            })
            
            # Apply format to headers
            for col_num, value in enumerate(df.columns.values):
                worksheet.write(0, col_num, value, header_format)
            
            # Apply format to data cells
            for row_num in range(1, len(df) + 1):
                for col_num in range(len(df.columns)):
                    value = df.iloc[row_num-1, col_num]
                    worksheet.write(row_num, col_num, value, cell_format)
            
            # Adjust column width
            for i, col in enumerate(df.columns):
                max_length = max(
                    df[col].astype(str).apply(len).max(),
                    len(str(col))
                )
                worksheet.set_column(i, i, max_length + 2)
    
    print(f"Histogram data saved to: {excel_path}")

def plot_histograms(data_loader, output_dir):
    """
    Plot histograms for each variable, add non-zero distribution subplot for variables with many zero values
    """
    # Load data
    X, y = data_loader.load_data(shuffle=False)
    feature_names = data_loader.get_feature_names()
    target_name = data_loader.get_target_name()
    
    # Merge all data and names
    all_data = np.column_stack((X, y))
    all_names = feature_names + [target_name]
    
    # Create histogram for each variable
    for i, name in enumerate(all_names):
        # Get data for current variable
        data = all_data[:, i]
        
        # Calculate ratio of zero values
        zero_ratio = np.sum(data == 0) / len(data)
        
        # Create main plot
        fig = plt.figure(figsize=(10, 7))
        
        # If subplot is needed, create figure with grid specification
        if zero_ratio > 0.3 and np.any(data != 0):
            # Create grid for main plot and subplot
            gs = fig.add_gridspec(2, 2)
            ax = fig.add_subplot(gs[:, 0:2])  # Main plot occupies full width
            axins = fig.add_subplot(gs[0, 1])  # Subplot in upper right corner
        else:
            ax = fig.add_subplot(111)
        
        # Plot main histogram using yellow color
        n, bins, patches = ax.hist(data, bins=30, color=MAIN_COLOR, edgecolor='black', alpha=0.7)
        
        # Set title to LaTeX format
        title = format_variable_name(name)
        ax.set_title(title, fontsize=22, pad=22, weight='bold')  # Variable name title uses 22pt, bold
            
        ax.set_xlabel('Value', fontsize=22, weight='bold')  # Axis labels use 22pt, bold
        ax.set_ylabel('Frequency', fontsize=22, weight='bold')  # Restore to normal y-axis label
        
        # Set tick font
        ax.tick_params(axis='both', which='major', labelsize=18)  # Tick labels use 18pt
        
        # Add grid
        ax.grid(True, linestyle='--', alpha=0.7)
        
        # If zero ratio exceeds 30% and non-zero values exist, add subplot showing non-zero distribution
        if zero_ratio > 0.3 and np.any(data != 0):
            # Get non-zero values
            non_zero_data = data[data != 0]
            
            # Plot histogram of non-zero values using blue color
            axins.hist(non_zero_data, bins=20, color=SUB_COLOR, edgecolor='black', alpha=0.7)
            axins.set_title('Non-zero Distribution', fontsize=22, weight='bold')  # Subplot title also uses 22pt, bold
            
            # Set subplot tick font
            axins.tick_params(axis='both', which='major', labelsize=18)  # Subplot tick labels use 18pt
            
            # Add subplot grid
            axins.grid(True, linestyle='--', alpha=0.4)
            
            # Add annotation for zero ratio
            ax.text(0.02, 0.98, f'Zero ratio: {zero_ratio:.1%}', 
                   transform=ax.transAxes, 
                   fontsize=20, # Annotation text uses 18pt
                   verticalalignment='top')
        
        # Adjust layout
        fig.tight_layout()
        
        # Save image as PNG format
        save_path = str(output_dir / f'histogram_{sanitize_filename(name)}.png')
        plt.savefig(save_path,
                   dpi=600,
                   format='png',
                   bbox_inches='tight',
                   facecolor='white',
                   edgecolor='none',
                   pil_kwargs={'compression': 'png_lzw'})
        plt.close()

def save_statistics(stats_df, data_loader):
    """
    Save statistical results to Excel file
    """
    # Get original data filename (without path)
    original_filename = Path(data_loader.data_path).stem
    
    # Create statistics directory (if not exists)
    stats_dir = Path(project_root) / 'feature_engineering' / 'statistics'
    stats_dir.mkdir(parents=True, exist_ok=True)
    
    # Create histogram subdirectory
    hist_dir = stats_dir / f'histograms_{original_filename}'
    hist_dir.mkdir(parents=True, exist_ok=True)
    
    # Create output file path
    output_path = stats_dir / f'data_distribution_{original_filename}.xlsx'
    
    # Create Excel writer
    with pd.ExcelWriter(output_path, engine='xlsxwriter') as writer:
        # Write data
        stats_df.to_excel(writer, index=False, sheet_name='Sheet1')
        
        # Get workbook and worksheet objects
        workbook = writer.book
        worksheet = writer.sheets['Sheet1']
        
        # Set cell format
        header_format = workbook.add_format({
            'font_name': 'Times New Roman',
            'font_size': 11,
            'bold': True,
            'align': 'center',
            'valign': 'vcenter'
        })
        
        cell_format = workbook.add_format({
            'font_name': 'Times New Roman',
            'font_size': 11,
            'align': 'center',
            'valign': 'vcenter',
            'num_format': '0.0'  # 设置数字格式为1位小数
        })
        
        # Apply format to headers
        for col_num, value in enumerate(stats_df.columns.values):
            worksheet.write(0, col_num, value, header_format)
        
        # Apply format to data cells
        for row_num in range(1, len(stats_df) + 1):
            for col_num in range(len(stats_df.columns)):
                value = stats_df.iloc[row_num-1, col_num]
                if col_num == 0:  # Unit column uses normal format
                    worksheet.write(row_num, col_num, value, cell_format)
                else:  # Numeric columns convert to float and use number format
                    try:
                        value = float(value)
                    except ValueError:
                        pass
                    worksheet.write(row_num, col_num, value, cell_format)
        
        # Adjust column width
        for i, col in enumerate(stats_df.columns):
            max_length = max(
                stats_df[col].astype(str).apply(len).max(),
                len(str(col))
            )
            worksheet.set_column(i, i, max_length + 2)
    
    print(f"Statistical results saved to: {output_path}")
    
    # Generate and save histograms
    plot_histograms(data_loader, hist_dir)
    print(f"Histograms saved to: {hist_dir}")
    
    # Save histogram data
    save_histogram_data(data_loader, hist_dir)

def main():
    """Main function"""
    # Create DataLoader instance
    data_loader = DataLoader()
    
    # Calculate statistical indicators
    stats_df = calculate_statistics(data_loader)
    
    # Save results
    save_statistics(stats_df, data_loader)
    
    # Print result preview
    print("\nStatistical results preview:")
    print(stats_df)

if __name__ == "__main__":
    main()