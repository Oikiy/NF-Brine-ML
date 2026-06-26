import pandas as pd
import numpy as np
import os
import sys

# # Define the path to the data directory
# input_dir = r"7th_batch/Input/MSData_v20_Model.xlsx"
# output_dir = r"7th_batch/Output"
# polymer_prop_dir = r"7th_batch/Input/polymer_prop.xlsx"
# solvent_prop_dir = r"7th_batch\Input\solvent_prop.xlsx"

def check_and_merge(df, merge_configs, verbose=False):
    """
    Check merge column availability and perform safe merges.
    
    Parameters:
    -----------
    df : pd.DataFrame
        The main dataframe to merge into
    merge_configs : list of tuples
        Each tuple should be (merge_key, property_df, property_df_name)
        - merge_key: column name to merge on
        - property_df: dataframe containing properties to merge
        - property_df_name: name of the property dataframe (for logging)
    verbose : bool
        Whether to print detailed merge status
    
    Returns:
    --------
    pd.DataFrame
        The merged dataframe
    """
    if verbose:
        print("\n=== Checking merge columns ===")
    
    for col_name, prop_df, prop_df_name in merge_configs:
        in_main_df = col_name in df.columns
        in_prop_df = col_name in prop_df.columns
        
        if verbose:
            print(f"\nColumn '{col_name}':")
            print(f"  - In main df: {in_main_df}")
            print(f"  - In {prop_df_name}: {in_prop_df}")
        
        if not in_main_df:
            if verbose:
                print(f"  ⚠ WARNING: '{col_name}' missing from main dataframe - merge will be skipped")
        elif not in_prop_df:
            if verbose:
                print(f"  ⚠ WARNING: '{col_name}' missing from {prop_df_name} - merge will fail")
        else:
            # Perform merge only if column exists in both dataframes
            df = df.merge(prop_df, on=col_name, how='left')
            if verbose:
                print(f"  ✓ Merged {prop_df_name}")
    
    if verbose:
        print("="*50)
    
    return df

def feature_engineering(df, AQ_MONOMER_PROP_PATH, ORG_MONOMER_PROP_PATH, SOLVENT_PROP_PATH,CATION_PROP_PATH,ANION_PROP_PATH,verbose=False):


    # Check if the required columns are present
    # These are columns needed for feature engineering with cations/anions
    required_columns = ['Dope1_Monomer1_Name','Dope1_Monomer2_Name','Dope2_Monomer1_Name','Dope2_Monomer2_Name','S1_Cation', 'S1_Anion', 'S2_Cation', 'S2_Anion']
    
    # Check which cation/anion columns exist
    available_cols = [col for col in required_columns if col in df.columns]
    missing_cols = [col for col in required_columns if col not in df.columns]
    
    if missing_cols:
        print(f"Warning: The following columns are missing and will be skipped: {missing_cols}")
        print(f"Available  columns: {available_cols}")

    # Check if the DataFrame is empty
    if df.empty:
        raise ValueError("Input dataframe is empty.")

    # Read monomer, solvent and solute properties
    try:
        df_aq_mon = pd.read_excel(AQ_MONOMER_PROP_PATH)
        df_org_mon = pd.read_excel(ORG_MONOMER_PROP_PATH)
        df_solvent = pd.read_excel(SOLVENT_PROP_PATH)
        df_cation = pd.read_excel(CATION_PROP_PATH)
        df_anion = pd.read_excel(ANION_PROP_PATH)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Feature engineering property file missing: {e}") from e

    # Set monomer and solvent names as index for easier prefixing
    organic_monomer_props = df_org_mon.set_index('org_mon')
    aqueous_monomer_props = df_aq_mon.set_index('aq_mon')
    solvent_props = df_solvent.set_index('sol')
    cation_props = df_cation.set_index('Cation')
    anion_props = df_anion.set_index('Anion')

    # Aqueous Monomer
    df_aq_mon_1 = aqueous_monomer_props.add_prefix('dope1_mon1_').reset_index().rename(columns={'aq_mon': 'Dope1_Monomer1_Name'})
    df_aq_mon_2 = aqueous_monomer_props.add_prefix('dope1_mon2_').reset_index().rename(columns={'aq_mon': 'Dope1_Monomer2_Name'})

    # Organic Monomer
    df_org_mon_1 = organic_monomer_props.add_prefix('dope2_mon1_').reset_index().rename(columns={'org_mon': 'Dope2_Monomer1_Name'})
    df_org_mon_2 = organic_monomer_props.add_prefix('dope2_mon2_').reset_index().rename(columns={'org_mon': 'Dope2_Monomer2_Name'})

    ## Solute
    # Prepare solute1 and solute2 property DataFrames with prefixes and renamed key columns
    # Note: add_prefix() doesn't affect index names, so we need to rename after reset_index()
    df_cation_S1 = cation_props.add_prefix('S1_').reset_index().rename(columns={'Cation': 'S1_Cation'})
    df_cation_S2 = cation_props.add_prefix('S2_').reset_index().rename(columns={'Cation': 'S2_Cation'})
    df_anion_S1 = anion_props.add_prefix('S1_').reset_index().rename(columns={'Anion': 'S1_Anion'})
    df_anion_S2 = anion_props.add_prefix('S2_').reset_index().rename(columns={'Anion': 'S2_Anion'})

    # Define merge configurations
    merge_configs = [
        ('Dope1_Monomer1_Name', df_aq_mon_1, 'df_aq_mon_1'),
        ('Dope1_Monomer2_Name', df_aq_mon_2, 'df_aq_mon_2'),
        ('Dope2_Monomer1_Name', df_org_mon_1, 'df_org_mon_1'),
        ('Dope2_Monomer2_Name', df_org_mon_2, 'df_org_mon_2'),        
        ('S1_Cation', df_cation_S1, 'df_cation_S1'),
        ('S2_Cation', df_cation_S2, 'df_cation_S2'),
        ('S1_Anion', df_anion_S1, 'df_anion_S1'),
        ('S2_Anion', df_anion_S2, 'df_anion_S2')
    ]
    
    # Check and merge using the reusable function
    df = check_and_merge(df, merge_configs, verbose=verbose)
    

    
    # ## Feature Engineering
    # # Add a column to check if the polymers and solvents = "No"

    # df['dope1_poly1_check'] = df['dope1_poly1'].apply(lambda x: 0 if x == "No" else 1)
    # df['dope1_poly2_check'] = df['dope1_poly2'].apply(lambda x: 0 if x == "No" else 1)
    # df['dope1_sol1_check'] = df['dope1_sol1'].apply(lambda x: 0 if x == "No" else 1)
    # df['dope1_sol2_check'] = df['dope1_sol2'].apply(lambda x: 0 if x == "No" else 1)

    # # # Compute all new columns as a dictionary
    # new_cols = {}


    # # Polymer averages
    # ratio_sum = df['dope1_poly1_mass'] + df['dope1_poly2_mass']
    # new_cols['avg_poly_mw'] = df['dope1_poly1_mw']*df['dope1_poly1_mass']/ratio_sum + df['dope1_poly2_mw']*df['dope1_poly2_mass']/ratio_sum
    # new_cols['avg_poly_density'] = df['dope1_poly1_density']*df['dope1_poly1_mass']/ratio_sum + df['dope1_poly2_density']*df['dope1_poly2_mass']/ratio_sum
    # new_cols['avg_poly_Y_s'] = df['dope1_poly1_Y_s']*df['dope1_poly1_mass']/ratio_sum + df['dope1_poly2_Y_s']*df['dope1_poly2_mass']/ratio_sum
    # new_cols['avg_poly_Y_sd'] = df['dope1_poly1_Y_sd']*df['dope1_poly1_mass']/ratio_sum + df['dope1_poly2_Y_sd']*df['dope1_poly2_mass']/ratio_sum
    # new_cols['avg_poly_Y_sp'] = df['dope1_poly1_Y_sp']*df['dope1_poly1_mass']/ratio_sum + df['dope1_poly2_Y_sp']*df['dope1_poly2_mass']/ratio_sum
    # new_cols['avg_poly_del'] = df['dope1_poly1_del']*df['dope1_poly1_mass']/ratio_sum + df['dope1_poly2_del']*df['dope1_poly2_mass']/ratio_sum
    # new_cols['avg_poly_del_D'] = df['dope1_poly1_del_D']*df['dope1_poly1_mass']/ratio_sum + df['dope1_poly2_del_D']*df['dope1_poly2_mass']/ratio_sum
    # new_cols['avg_poly_del_p'] = df['dope1_poly1_del_p']*df['dope1_poly1_mass']/ratio_sum + df['dope1_poly2_del_p']*df['dope1_poly2_mass']/ratio_sum
    # new_cols['avg_poly_del_H'] = df['dope1_poly1_del_H']*df['dope1_poly1_mass']/ratio_sum + df['dope1_poly2_del_H']*df['dope1_poly2_mass']/ratio_sum
    # new_cols['avg_poly_R_o'] = df['dope1_poly1_R_o']*df['dope1_poly1_mass']/ratio_sum + df['dope1_poly2_R_o']*df['dope1_poly2_mass']/ratio_sum

    # # Solvent averages
    # sol_ratio_sum = df['dope1_sol1_mass'] + df['dope1_sol2_mass']
    # new_cols['avg_sol_TPSA'] = df['dope1_sol1_TPSA']*df['dope1_sol1_mass']/sol_ratio_sum + df['dope1_sol2_TPSA']*df['dope1_sol2_mass']/sol_ratio_sum
    # new_cols['avg_sol_mw'] = df['dope1_sol1_mw']*df['dope1_sol1_mass']/sol_ratio_sum + df['dope1_sol2_mw']*df['dope1_sol2_mass']/sol_ratio_sum
    # new_cols['avg_sol_density'] = df['dope1_sol1_density']*df['dope1_sol1_mass']/sol_ratio_sum + df['dope1_sol2_density']*df['dope1_sol2_mass']/sol_ratio_sum
    # new_cols['avg_sol_visc'] = df['dope1_sol1_visc']*df['dope1_sol1_mass']/sol_ratio_sum + df['dope1_sol2_visc']*df['dope1_sol2_mass']/sol_ratio_sum
    # new_cols['avg_sol_surface_tension'] = df['dope1_sol1_surface_tension']*df['dope1_sol1_mass']/sol_ratio_sum + df['dope1_sol2_surface_tension']*df['dope1_sol2_mass']/sol_ratio_sum
    # new_cols['avg_sol_complexity'] = df['dope1_sol1_complexity']*df['dope1_sol1_mass']/sol_ratio_sum + df['dope1_sol2_complexity']*df['dope1_sol2_mass']/sol_ratio_sum
    # new_cols['avg_sol_BP'] = df['dope1_sol1_BP']*df['dope1_sol1_mass']/sol_ratio_sum + df['dope1_sol2_BP']*df['dope1_sol2_mass']/sol_ratio_sum
    # new_cols['avg_sol_VP'] = df['dope1_sol1_VP']*df['dope1_sol1_mass']/sol_ratio_sum + df['dope1_sol2_VP']*df['dope1_sol2_mass']/sol_ratio_sum
    # new_cols['avg_sol_HoV'] = df['dope1_sol1_HoV']*df['dope1_sol1_mass']/sol_ratio_sum + df['dope1_sol2_HoV']*df['dope1_sol2_mass']/sol_ratio_sum
    # new_cols['avg_sol_SpHC'] = df['dope1_sol1_SpHC']*df['dope1_sol1_mass']/sol_ratio_sum + df['dope1_sol2_SpHC']*df['dope1_sol2_mass']/sol_ratio_sum
    # new_cols['avg_sol_del'] = df['dope1_sol1_del']*df['dope1_sol1_mass']/sol_ratio_sum + df['dope1_sol2_del']*df['dope1_sol2_mass']/sol_ratio_sum
    # new_cols['avg_sol_del_D'] = df['dope1_sol1_del_D']*df['dope1_sol1_mass']/sol_ratio_sum + df['dope1_sol2_del_D']*df['dope1_sol2_mass']/sol_ratio_sum
    # new_cols['avg_sol_del_p'] = df['dope1_sol1_del_p']*df['dope1_sol1_mass']/sol_ratio_sum + df['dope1_sol2_del_p']*df['dope1_sol2_mass']/sol_ratio_sum
    # new_cols['avg_sol_del_H'] = df['dope1_sol1_del_H']*df['dope1_sol1_mass']/sol_ratio_sum + df['dope1_sol2_del_H']*df['dope1_sol2_mass']/sol_ratio_sum

    # # comb_sol_SMILES as before (no performance issue)
    # new_cols['comb_sol_SMILES'] = np.where(
    #     (df['dope1_sol1_SMILES'] == 'no') & (df['dope1_sol2_SMILES'] == 'no'),
    #     'no',
    #     np.where(
    #         df['dope1_sol1_SMILES'] == 'no',
    #         df['dope1_sol2_SMILES'],
    #         np.where(
    #             df['dope1_sol2_SMILES'] == 'no',
    #             df['dope1_sol1_SMILES'],
    #             df['dope1_sol1_SMILES'] + '_' + df['dope1_sol2_SMILES']
    #         )
    #     )
    # )

    # # Polymer-solution interactive distance
    # new_cols['R_a'] = (4*(new_cols['avg_poly_del_D']-new_cols['avg_sol_del_D'])**2 +
    #                    (new_cols['avg_poly_del_p']-new_cols['avg_sol_del_p'])**2 +
    #                    (new_cols['avg_poly_del_H']-new_cols['avg_sol_del_H'])**2)**0.5

    # # RED
    # new_cols['RED'] = new_cols['R_a'] / new_cols['avg_poly_R_o']

    # # Solubility scale
    # new_cols['solubility_scale'] = np.where(
    #     new_cols['RED'] <= 0.5, 2,
    #     np.where(new_cols['RED'] <= 1, 1,
    #              np.where(new_cols['RED'] <= 1.5, 0,
    #                       np.where(new_cols['RED'] <= 2, -1, -2)))
    # )

    # # Estimated polymer solution density
    # new_cols['est_poly_sol_density'] = (
    #     df['dope1_poly1_density']*df['dope1_poly1_mass'] +
    #     df['dope1_poly2_density']*df['dope1_poly2_mass'] +
    #     df['dope1_sol1_density']*df['dope1_sol1_mass'] +
    #     df['dope1_sol2_density']*df['dope1_sol2_mass']
    # )

    # # Estimated polymer solution volume
    # new_cols['est_poly_sol_volume'] = (
    #     np.where(df['dope1_poly1_density']!=0, df['dope1_poly1_mass']/df['dope1_poly1_density'],0) +
    #     np.where(df['dope1_poly2_density']!=0, df['dope1_poly2_mass']/df['dope1_poly2_density'],0) +
    #     np.where(df['dope1_sol1_density']!=0, df['dope1_sol1_mass']/df['dope1_sol1_density'],0) +
    #     np.where(df['dope1_sol2_density']!=0, df['dope1_sol2_mass']/df['dope1_sol2_density'],0)
    # )

    # # Estimated polymer solution concentration
    # new_cols['est_poly_sol_concentration'] = (df['dope1_poly1_mass']+df['dope1_poly2_mass'])/new_cols['est_poly_sol_volume']

    # # Flory-Huggins parameter
    # new_cols['Flory_Huggins'] = np.where(
    #     new_cols['solubility_scale'] == 2, 0.25,
    #     np.where(new_cols['solubility_scale'] == 1, 0.4,
    #              np.where(new_cols['solubility_scale'] == 0, 0.55,
    #                       np.where(new_cols['solubility_scale'] == -1, 0.7, 0.95)))
    # )

    # # Exponential factor a
    # new_cols['a'] = np.where(
    #     new_cols['solubility_scale'] == 2, 0.75,
    #     np.where(new_cols['solubility_scale'] == 1, 0.65,
    #              np.where(new_cols['solubility_scale'] == 0, 0.55,
    #                       np.where(new_cols['solubility_scale'] == -1, 0.45, 0.35)))
    # )

    # # Kuhn_Mark_Houwink coefficient
    # new_cols['Kuhn_Mark_Houwink'] = np.where(
    #     new_cols['solubility_scale'] == 2, 0.001,
    #     np.where(new_cols['solubility_scale'] == 1, 0.0005,
    #              np.where(new_cols['solubility_scale'] == 0, 0.00025,
    #                       np.where(new_cols['solubility_scale'] == -1, 0.000125, 0.0000625)))
    # )

    # # Intrinsic viscosity
    # new_cols['est_poly_sol_intrinsic_viscosity'] = (
    #     new_cols['Kuhn_Mark_Houwink'] * (new_cols['avg_poly_mw']**new_cols['a'])
    # )

    # # Specific viscosity
    # new_cols['est_poly_sol_specific_viscosity'] = (
    #     new_cols['est_poly_sol_intrinsic_viscosity'] * new_cols['est_poly_sol_concentration']*100 +
    #     (new_cols['est_poly_sol_concentration']**2) *
    #     ((new_cols['est_poly_sol_intrinsic_viscosity']*100)**2) * new_cols['Flory_Huggins']
    # )

    # # Solution viscosity in Pa.s
    # new_cols['est_poly_sol_viscosity'] = (
    #     (new_cols['est_poly_sol_specific_viscosity'] * new_cols['avg_sol_visc'] + new_cols['avg_sol_visc'])*0.001
    # )

    # new_cols['Injection_flux'] = df['dope1_flowrate'] * 0.000001 / (60*60) / ((df['dope1_needle_diameter']/2000)**2) * 3.14


    # # Reynolds number
    # new_cols['Reynolds_number'] = (
    #     new_cols['Injection_flux'] * new_cols['est_poly_sol_density'] * 0.0005 / new_cols['est_poly_sol_viscosity']
    # )

    # # Concatenate all new columns at once
    # df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    return df