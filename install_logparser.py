#!/usr/bin/env python3
"""
INSTALLATION OFFICIELLE LOGPARSER3
Suivi strict des consignes de LogPai
"""

import subprocess
import sys
import os

def install_logparser():
    """Installe logparser3 selon la documentation officielle"""
    
    print("🔧 INSTALLATION LOGPARSER3 OFFICIELLE")
    print("=" * 50)
    
    # Liste des packages selon la documentation
    packages = [
        "regex==2022.3.2",  # Version spécifique recommandée
        "numpy",
        "pandas", 
        "scipy",
        "scikit-learn",
        "logparser3"
    ]
    
    for package in packages:
        print(f"📦 Installation de {package}...")
        try:
            # Utilisation de pip comme recommandé
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✅ {package} installé")
        except subprocess.CalledProcessError as e:
            print(f"❌ Erreur installation {package}: {e}")
            return False
    
    print("\n🎉 INSTALLATION TERMINÉE!")
    return True

def test_installation():
    """Teste l'installation comme dans la documentation"""
    
    print("\n🧪 TEST DE L'INSTALLATION")
    print("=" * 50)
    
    try:
        # Test de l'import de base
        from logparser.Drain import LogParser
        print("✅ logparser.Drain importé avec succès")
        
        # Test de la configuration
        log_format = '<Date> <Time> <Level> <Component>: <Content>'
        parser = LogParser(
            log_format=log_format,
            indir='./data/raw/android',
            outdir='./data/processed/drain',
            depth=4,
            st=0.5
        )
        print("✅ Parser Drain configuré avec succès")
        
        return True
        
    except ImportError as e:
        print(f"❌ Erreur d'import: {e}")
        return False
    except Exception as e:
        print(f"❌ Erreur configuration: {e}")
        return False

if __name__ == "__main__":
    if install_logparser():
        test_installation()