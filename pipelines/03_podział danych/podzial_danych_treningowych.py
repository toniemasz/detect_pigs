"""Nazwane, niezmienne podziały całych nagrań."""

def render_split():
    import streamlit as st
    from services.datasets import dataset_catalog, load_dataset, save_dataset
    from services.ml import dataset_experiments
    from services.recordings import read_registry

    st.set_page_config(page_title='Zbiory i eksperymenty', layout='wide')
    st.title('Zbiory i eksperymenty')
    records = read_registry()
    catalog = dataset_catalog()
    selected = st.selectbox('Zbiór', ['＋ Nowy zbiór', *catalog])
    source = None if selected == '＋ Nowy zbiór' else load_dataset(selected)
    if source:
        st.write(source['recordings'])
        st.dataframe(dataset_experiments(selected), use_container_width=True)
        st.caption('Zmianę składu zapisz pod nową nazwą.')
    with st.form('dataset'):
        name = st.text_input('Nazwa nowego zbioru').strip()
        split = {part: st.multiselect(part, list(records), default=source['recordings'][part] if source else [])
                 for part in ('train', 'val', 'test')}
        submitted = st.form_submit_button('Zapisz nowy zbiór')
    if submitted:
        try:
            save_dataset(name, split)
        except Exception as exc:
            st.error(str(exc))
        else:
            st.success(f'Zapisano zbiór {name}.')


if __name__ == '__main__':
    render_split()
