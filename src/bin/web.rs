use dcv::{AxisLabels, ItemMap, RegionLabels, RenderConfig, renderer};

const BUNDLED_ITEMS: &[u8] = include_bytes!("../../data/items.json");

fn main() {
    console_error_panic_hook::set_once();
    let _ = console_log::init_with_level(log::Level::Warn);

    let (map, load_report) = match ItemMap::load_from_json_bytes_with_report(BUNDLED_ITEMS) {
        Ok(loaded) => loaded,
        Err(err) => {
            log::warn!("failed to load bundled items.json: {err}");
            (ItemMap::new(), Default::default())
        }
    };

    let render_config = RenderConfig {
        axis_labels: AxisLabels {
            east: "Cloud".to_owned(),
            west: "On-Prem".to_owned(),
            north: "Backend".to_owned(),
            south: "Frontend".to_owned(),
            up: "Stable".to_owned(),
            down: "Experimental".to_owned(),
        },
        region_labels: RegionLabels {
            north_east: "Backend Cloud".to_owned(),
            north_west: "Backend On-Prem".to_owned(),
            south_east: "Frontend Cloud".to_owned(),
            south_west: "Frontend On-Prem".to_owned(),
            up: "Stable".to_owned(),
            down: "Experimental".to_owned(),
        },
        save_path: None,
        view_settings_path: None,
        load_report,
        ..RenderConfig::default()
    };

    if let Err(err) = renderer::run(map, "3D Data Explorer", render_config) {
        log::error!("renderer failed: {err}");
    }
}
