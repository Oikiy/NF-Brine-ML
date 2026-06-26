import pandas as pd

def data_augmentation(df):

    
    required_columns = [
        'Dope1_Monomer1_Name', 
        'Dope1_Monomer1_Mass',       
        'Dope1_Monomer2_Name',
        'Dope1_Monomer2_Mass', 
        'Dope1_Solvent1_Name',
        'Dope1_Solvent1_Mass', 
        'Dope1_Solvent2_Name', 
        'Dope1_Solvent2_Mass',
        'Dope1_Add1_Name', 
        'Dope1_Add1_Mass', 
        'Dope1_Add2_Name', 
        'Dope1_Add2_Mass',
        'Dope2_Monomer1_Name',
        'Dope2_Monomer1_Mass', 
        'Dope2_Monomer2_Name', 
        'Dope2_Monomer2_Mass',
        'Dope2_Solvent1_Name', 
        'Dope2_Solvent1_Mass', 
        'Dope2_Solvent2_Name',
        'Dope2_Solvent2_Mass', 
        'Dope2_Add_Name', 
        'Dope2_Add_Mass',
        'Solute1_Type', 
        'Solute1_Name',
        'Solute1_Feed_ppm', 
        'S1_Cation', 
        'S1_Anion', 
        'Solute2_Type',
        'Solute2_Name', 
        'Solute2_Feed_ppm', 
        'S2_Cation', 
        'S2_Anion',
        'solute1_Rejection',
        'solute2_Rejection'
        ]
    
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    original_df = df.copy()

    # Swap polymer columns all of dope 1 at once
    d1_polymer_swapped = df.assign(
        Dope1_Monomer1_Name=df['Dope1_Monomer2_Name'],
        Dope1_Monomer2_Name=df['Dope1_Monomer1_Name'],
        Dope1_Monomer1_Mass=df['Dope1_Monomer2_Mass'],        
        Dope1_Monomer2_Mass=df['Dope1_Monomer1_Mass'],
    )

    df_augmented = pd.concat([original_df, d1_polymer_swapped], ignore_index=True)

    # Swap solvent columns all of dope 1 at once
    d1_solvent_swapped = df.assign(

        Dope1_Solvent1_Name=df['Dope1_Solvent2_Name'],
        Dope1_Solvent2_Name=df['Dope1_Solvent1_Name'],        
        Dope1_Solvent2_Mass=df['Dope1_Solvent1_Mass'],
        Dope1_Solvent1_Mass=df['Dope1_Solvent2_Mass'],
    )

    df_augmented = pd.concat([df_augmented, d1_solvent_swapped], ignore_index=True)

    # Swap additives columns all of dope 1 at once
    d1_add_swapped = df.assign(
        Dope1_Add1_Name=df['Dope1_Add2_Name'],
        Dope1_Add2_Name=df['Dope1_Add1_Name'],
        Dope1_Add1_Mass=df['Dope1_Add2_Mass'],
        Dope1_Add2_Mass=df['Dope1_Add1_Mass'],
    )

    df_augmented = pd.concat([df_augmented, d1_add_swapped], ignore_index=True)

    # Swap polymer columns all of dope 2 at once
    d2_polymer_swapped = df.assign(
        Dope2_Monomer1_Name=df['Dope2_Monomer2_Name'],
        Dope2_Monomer2_Name=df['Dope2_Monomer1_Name'],
        Dope2_Monomer1_Mass=df['Dope2_Monomer2_Mass'],
        Dope2_Monomer2_Mass=df['Dope2_Monomer1_Mass'],
    )

    df_augmented = pd.concat([df_augmented, d2_polymer_swapped], ignore_index=True)

    # Swap solvent columns all of dope 1 at once
    d2_solvent_swapped = df.assign(
        Dope2_Solvent1_Name=df['Dope2_Solvent2_Name'],
        Dope2_Solvent2_Name=df['Dope2_Solvent1_Name'],
        Dope2_Solvent1_Mass=df['Dope2_Solvent2_Mass'],
        Dope2_Solvent2_Mass=df['Dope2_Solvent1_Mass'],

    )

    df_augmented = pd.concat([df_augmented, d2_solvent_swapped], ignore_index=True)

    # # Swap additives columns all of dope 1 at once
    # d2_add_swapped = df.assign(
    #     Dope2_add1=df['Dope2_Add2_Name'],
    #     Dope2_add2=df['Dope2_Add1_Name'],
    #     Dope2_Add1_Mass=df['Dope2_Add2_Mass'],
    #     Dope2_Add2_Mass=df['Dope2_Add1_Mass'],

    # )

    # df_augmented = pd.concat([df_augmented, d2_add_swapped], ignore_index=True)

    # Swap solute 1 and solute 2 information
    solute_swapped = df_augmented.assign(
        Solute1_Type=df_augmented['Solute2_Type'],
        Solute1_Name=df_augmented['Solute2_Name'],
        Solute1_Feed_ppm=df_augmented['Solute2_Feed_ppm'],
        S1_Cation=df_augmented['S2_Cation'],
        S1_Anion=df_augmented['S2_Anion'],
        Solute2_Type=df_augmented['Solute1_Type'],
        Solute2_Name=df_augmented['Solute1_Name'],
        Solute2_Feed_ppm=df_augmented['Solute1_Feed_ppm'],
        S2_Cation=df_augmented['S1_Cation'],
        S2_Anion=df_augmented['S1_Anion'],
        solute1_Rejection=df_augmented['solute2_Rejection'],
        solute2_Rejection=df_augmented['solute1_Rejection']
    )
    df_augmented = pd.concat([df_augmented, solute_swapped], ignore_index=True)

    return df_augmented