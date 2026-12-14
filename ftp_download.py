import os
import tarfile
from huggingface_hub import hf_hub_download, snapshot_download


def main():
    ftw_path = "data/ftw"
    countries = [
        country for country in os.listdir(ftw_path) 
        if os.path.isdir(os.path.join(ftw_path, country)
    )]

    tar_path = "data/dataset"
    ftp_path = "data/planet"
    for country in countries:
        country_path = os.path.join(ftp_path, country)
        if not os.path.exists(os.path.join(tar_path, f"{country}.tar")):
            path = hf_hub_download(
                "taylor-geospatial/ftw-planet", 
                f"dataset/{country}.tar", 
                repo_type="dataset", 
                local_dir="data"
            )
        if not os.path.exists(country_path):
            file = tarfile.open(os.path.join(tar_path, f"{country}.tar"))
            file.extractall(country_path)
            file.close()
            

if __name__ == '__main__':
    main()