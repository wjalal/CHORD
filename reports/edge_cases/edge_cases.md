# Edge-case review sheet

51 candidate sets from the WDI v1 and v1-bridge test splits, 3 per stratum (twin type × oracle verdict). Judge each set from the images alone, then compare with the oracle. Fill `human_verdict` (valid / invalid / ambiguous) and `notes` in `edge_cases.csv`.

## E01 · wdi_v1 · chart_type_variant / valid

**Q:** In 2020, was female or male unemployment rate higher in Peru?  
Operation: `aligned_comparison` · oracle: **valid** (aligned_entities_years)

![chart_type_variant](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_4f1a106460b51137.png)
![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_476c7f1692dcf789.png)

Charts: `c_4f1a106460b51137` (chart_type_variant), `c_476c7f1692dcf789` (original)

## E02 · wdi_v1 · chart_type_variant / valid

**Q:** Which country among Afghanistan, Austria and Eritrea had the largest female-minus-male gap in labor force participation rate in 2020?  
Operation: `difference_ratio` · oracle: **valid** (aligned_entities_years)

![chart_type_variant](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_d5227dc5b09d74f2.png)
![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_9fb574bdad6a7e48.png)

Charts: `c_d5227dc5b09d74f2` (chart_type_variant), `c_9fb574bdad6a7e48` (original)

## E03 · wdi_v1 · chart_type_variant / valid

**Q:** Between 2016 and 2020, did female or male life expectancy at birth in Timor-Leste grow by a larger percentage?  
Operation: `trend_alignment` · oracle: **valid** (aligned_entities_years)

![chart_type_variant](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_b3e108accf3f0f58.png)
![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_dcb9a3b5c4921b7a.png)

Charts: `c_b3e108accf3f0f58` (chart_type_variant), `c_dcb9a3b5c4921b7a` (original)

## E04 · wdi_v1 · entity_drop / invalid

**Q:** Which was greater in West Bank and Gaza in 2020: female unemployment rate or male unemployment rate?  
Operation: `aligned_comparison` · oracle: **invalid** (missing_required_entity)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_11cbfade0803c605.png)
![entity_drop](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_039fee84e22b053b.png)

Charts: `c_11cbfade0803c605` (original), `c_039fee84e22b053b` (entity_drop)

## E05 · wdi_v1 · entity_drop / invalid

**Q:** In 2020, which of Austria, Northern Mariana Islands and Solomon Islands had the highest ratio of female to male life expectancy at birth?  
Operation: `difference_ratio` · oracle: **invalid** (missing_required_entity)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_d19e71131ee392af.png)
![entity_drop](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_8ad207ca064fc2cb.png)

Charts: `c_d19e71131ee392af` (original), `c_8ad207ca064fc2cb` (entity_drop)

## E06 · wdi_v1 · entity_drop / invalid

**Q:** What was the difference between female and male unemployment rate in Azerbaijan in 2020 (female minus male), in percentage points?  
Operation: `difference_ratio` · oracle: **invalid** (missing_required_entity)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_02784ce523afad87.png)
![entity_drop](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_f9c0f081c062b443.png)

Charts: `c_02784ce523afad87` (original), `c_f9c0f081c062b443` (entity_drop)

## E07 · wdi_v1 · entity_drop / valid

**Q:** In 2020, how large was the female-minus-male gap in unemployment rate for Turkmenistan, in percentage points?  
Operation: `difference_ratio` · oracle: **valid** (aligned_entities_years)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_11cbfade0803c605.png)
![entity_drop](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_039fee84e22b053b.png)

Charts: `c_11cbfade0803c605` (original), `c_039fee84e22b053b` (entity_drop)

## E08 · wdi_v1 · entity_drop / valid

**Q:** Between 2016 and 2020, did female or male life expectancy at birth in San Marino grow by a larger percentage?  
Operation: `trend_alignment` · oracle: **valid** (aligned_entities_years)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_edc3b6b1ec5eda02.png)
![entity_drop](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_31136d7b0cb29e44.png)

Charts: `c_edc3b6b1ec5eda02` (original), `c_31136d7b0cb29e44` (entity_drop)

## E09 · wdi_v1 · entity_drop / valid

**Q:** Between 2016 and 2020, did female or male life expectancy at birth in Timor-Leste grow by a larger percentage?  
Operation: `trend_alignment` · oracle: **valid** (aligned_entities_years)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_48bfdca89ab1e333.png)
![entity_drop](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_3bcdffaae13f2e86.png)

Charts: `c_48bfdca89ab1e333` (original), `c_3bcdffaae13f2e86` (entity_drop)

## E10 · wdi_v1 · index_normalize / invalid

**Q:** What was the difference between female and male life expectancy at birth in El Salvador in 2020 (female minus male), in years?  
Operation: `difference_ratio` · oracle: **invalid** (normalized_vs_absolute_no_base)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_edc3b6b1ec5eda02.png)
![index_normalize](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_ee993e22c47bea75.png)

Charts: `c_edc3b6b1ec5eda02` (original), `c_ee993e22c47bea75` (index_normalize)

## E11 · wdi_v1 · index_normalize / invalid

**Q:** In 2019, which of Egypt, Arab Rep., St. Martin (French part) and New Caledonia showed the smallest difference between female and male life expectancy at birth (female minus male)?  
Operation: `difference_ratio` · oracle: **invalid** (normalized_vs_absolute_no_base)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_dd8c897517585059.png)
![index_normalize](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_9d72d7bcc9cd3c85.png)

Charts: `c_dd8c897517585059` (original), `c_9d72d7bcc9cd3c85` (index_normalize)

## E12 · wdi_v1 · index_normalize / invalid

**Q:** Which country among Gabon, Slovenia and Ukraine had the largest female-minus-male gap in labor force participation rate in 2020?  
Operation: `difference_ratio` · oracle: **invalid** (normalized_vs_absolute_no_base)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_2f08800f23ccc64f.png)
![index_normalize](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_bd6f6ae45706d9f5.png)

Charts: `c_2f08800f23ccc64f` (original), `c_bd6f6ae45706d9f5` (index_normalize)

## E13 · wdi_v1 · index_normalize / valid

**Q:** Which had the larger percentage change from 2016 to 2020 in Costa Rica: female or male life expectancy at birth?  
Operation: `trend_alignment` · oracle: **valid** (aligned_entities_years, converted_normalization_ignored_scale_invariant)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_064bd560313fac72.png)
![index_normalize](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_701577575a90c466.png)

Charts: `c_064bd560313fac72` (original), `c_701577575a90c466` (index_normalize)

## E14 · wdi_v1 · index_normalize / valid

**Q:** Between 2016 and 2020, did female or male unemployment rate in Malawi grow by a larger percentage?  
Operation: `trend_alignment` · oracle: **valid** (aligned_entities_years, converted_normalization_ignored_scale_invariant)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_c12f183c7d42f7c1.png)
![index_normalize](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_054d32c2afafb578.png)

Charts: `c_c12f183c7d42f7c1` (original), `c_054d32c2afafb578` (index_normalize)

## E15 · wdi_v1 · index_normalize / valid

**Q:** Between 2016 and 2020, did female or male unemployment rate in Turkmenistan grow by a larger percentage?  
Operation: `trend_alignment` · oracle: **valid** (aligned_entities_years, converted_normalization_ignored_scale_invariant)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_11cbfade0803c605.png)
![index_normalize](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_140c173ad97acb54.png)

Charts: `c_11cbfade0803c605` (original), `c_140c173ad97acb54` (index_normalize)

## E16 · wdi_v1 · log_display / valid

**Q:** Which was greater in Belgium in 2020: female unemployment rate or male unemployment rate?  
Operation: `aligned_comparison` · oracle: **valid** (aligned_entities_years)

![log_display](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_7e6c7cc9143f4467.png)
![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_fa6858e252f9cd02.png)

Charts: `c_7e6c7cc9143f4467` (log_display), `c_fa6858e252f9cd02` (original)

## E17 · wdi_v1 · log_display / valid

**Q:** What was the difference between female and male life expectancy at birth in El Salvador in 2020 (female minus male), in years?  
Operation: `difference_ratio` · oracle: **valid** (aligned_entities_years)

![log_display](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_51e7df3909fe9e1d.png)
![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_06f59135df8a4902.png)

Charts: `c_51e7df3909fe9e1d` (log_display), `c_06f59135df8a4902` (original)

## E18 · wdi_v1 · log_display / valid

**Q:** In 2020, how large was the female-minus-male gap in labor force participation rate for Eritrea, in percentage points?  
Operation: `difference_ratio` · oracle: **valid** (aligned_entities_years)

![log_display](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_712adf99bf4e33f0.png)
![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_9fb574bdad6a7e48.png)

Charts: `c_712adf99bf4e33f0` (log_display), `c_9fb574bdad6a7e48` (original)

## E19 · wdi_v1 · measure_swap / invalid

**Q:** Between 2016 and 2020, did female or male unemployment rate in Malawi grow by a larger percentage?  
Operation: `trend_alignment` · oracle: **invalid** (measure_definition_mismatch)

![measure_swap](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_6cf7994c813e6fde.png)
![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_fa6858e252f9cd02.png)

Charts: `c_6cf7994c813e6fde` (measure_swap), `c_fa6858e252f9cd02` (original)

## E20 · wdi_v1 · measure_swap / invalid

**Q:** Which country among Bahamas, The, El Salvador and San Marino had the largest female-minus-male gap in life expectancy at birth in 2020?  
Operation: `difference_ratio` · oracle: **invalid** (measure_definition_mismatch)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_edc3b6b1ec5eda02.png)
![measure_swap](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_e622ceba96544095.png)

Charts: `c_edc3b6b1ec5eda02` (original), `c_e622ceba96544095` (measure_swap)

## E21 · wdi_v1 · measure_swap / invalid

**Q:** Between 2016 and 2020, did female or male life expectancy at birth in San Marino grow by a larger percentage?  
Operation: `trend_alignment` · oracle: **invalid** (measure_definition_mismatch)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_edc3b6b1ec5eda02.png)
![measure_swap](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_e622ceba96544095.png)

Charts: `c_edc3b6b1ec5eda02` (original), `c_e622ceba96544095` (measure_swap)

## E22 · wdi_v1 · time_slice / invalid

**Q:** Which was greater in San Marino in 2020: female life expectancy at birth or male life expectancy at birth?  
Operation: `aligned_comparison` · oracle: **invalid** (missing_required_year)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_edc3b6b1ec5eda02.png)
![time_slice](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_6111d4358452e23e.png)

Charts: `c_edc3b6b1ec5eda02` (original), `c_6111d4358452e23e` (time_slice)

## E23 · wdi_v1 · time_slice / invalid

**Q:** What was the difference between female and male labor force participation rate in Cuba in 2020 (female minus male), in percentage points?  
Operation: `difference_ratio` · oracle: **invalid** (missing_required_year)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_678f76c001fbc0c4.png)
![time_slice](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_3cbef954a2e3d875.png)

Charts: `c_678f76c001fbc0c4` (original), `c_3cbef954a2e3d875` (time_slice)

## E24 · wdi_v1 · time_slice / invalid

**Q:** In 2020, was female or male life expectancy at birth higher in Barbados?  
Operation: `aligned_comparison` · oracle: **invalid** (missing_required_year)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_064bd560313fac72.png)
![time_slice](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_9d4fd98fdc59abd6.png)

Charts: `c_064bd560313fac72` (original), `c_9d4fd98fdc59abd6` (time_slice)

## E25 · wdi_v1 · unit_convert / valid

**Q:** In 2020, which of Barbados, Costa Rica and Denmark showed the biggest difference between female and male life expectancy at birth (female minus male)?  
Operation: `difference_ratio` · oracle: **valid** (aligned_entities_years, converted_unit)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_064bd560313fac72.png)
![unit_convert](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_d93698950bbed8f4.png)

Charts: `c_064bd560313fac72` (original), `c_d93698950bbed8f4` (unit_convert)

## E26 · wdi_v1 · unit_convert / valid

**Q:** Between 2016 and 2020, did female or male unemployment rate in Malawi grow by a larger percentage?  
Operation: `trend_alignment` · oracle: **valid** (aligned_entities_years, converted_unit)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_c12f183c7d42f7c1.png)
![unit_convert](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_c043b1c724645636.png)

Charts: `c_c12f183c7d42f7c1` (original), `c_c043b1c724645636` (unit_convert)

## E27 · wdi_v1 · unit_convert / valid

**Q:** What was the difference between female and male life expectancy at birth in Nicaragua in 2020 (female minus male), in years?  
Operation: `difference_ratio` · oracle: **valid** (aligned_entities_years, converted_unit)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_47f1ac21c8f4f87a.png)
![unit_convert](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1/charts/c_f81699292488f685.png)

Charts: `c_47f1ac21c8f4f87a` (original), `c_f81699292488f685` (unit_convert)

## E28 · wdi_v1_bridge · bridge_union / valid

**Q:** Which country among Bahamas, The, Iraq and Lebanon had the largest female-to-male ratio of unemployment rate in 2020?  
Operation: `difference_ratio` · oracle: **valid** (union_coverage, aligned_entities_years)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_f58569ee194858ad.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_57619c4764f3bbbf.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_cd79106d2dd638c9.png)

Charts: `c_f58569ee194858ad` (original), `c_57619c4764f3bbbf` (entity_split), `c_cd79106d2dd638c9` (entity_split)

## E29 · wdi_v1_bridge · bridge_union / valid

**Q:** Which country among Afghanistan, Austria and Eritrea had the smallest female-minus-male gap in labor force participation rate in 2019?  
Operation: `difference_ratio` · oracle: **valid** (union_coverage, aligned_entities_years)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_7ed1e552fe0856d2.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_9e03c90c975757ee.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_cc7f2e474a5901a3.png)

Charts: `c_7ed1e552fe0856d2` (original), `c_9e03c90c975757ee` (entity_split), `c_cc7f2e474a5901a3` (entity_split)

## E30 · wdi_v1_bridge · bridge_union / valid

**Q:** Which country among Afghanistan, Austria and Eritrea had the largest female-to-male ratio of labor force participation rate in 2020?  
Operation: `difference_ratio` · oracle: **valid** (union_coverage, aligned_entities_years)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_7ed1e552fe0856d2.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_9e03c90c975757ee.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_cc7f2e474a5901a3.png)

Charts: `c_7ed1e552fe0856d2` (original), `c_9e03c90c975757ee` (entity_split), `c_cc7f2e474a5901a3` (entity_split)

## E31 · wdi_v1_bridge · chart_type_variant / valid

**Q:** What was the difference between female and male life expectancy at birth in New Caledonia in 2020 (female minus male), in years?  
Operation: `difference_ratio` · oracle: **valid** (aligned_entities_years)

![chart_type_variant](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_6be47ebef8229e69.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_53754ebb0deca4a8.png)

Charts: `c_6be47ebef8229e69` (chart_type_variant), `c_53754ebb0deca4a8` (entity_split)

## E32 · wdi_v1_bridge · chart_type_variant / valid

**Q:** In 2020, which of Costa Rica, Kazakhstan and North Macedonia showed the biggest difference between female and male unemployment rate (female minus male)?  
Operation: `difference_ratio` · oracle: **valid** (union_coverage, aligned_entities_years)

![chart_type_variant](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_8209b143ab04f3bd.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_6d14158e5b5e9f83.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_cb28a46572ce0d98.png)

Charts: `c_8209b143ab04f3bd` (chart_type_variant), `c_6d14158e5b5e9f83` (entity_split), `c_cb28a46572ce0d98` (entity_split)

## E33 · wdi_v1_bridge · chart_type_variant / valid

**Q:** In 2019, which of Bahamas, The, El Salvador and San Marino showed the smallest difference between female and male life expectancy at birth (female minus male)?  
Operation: `difference_ratio` · oracle: **valid** (union_coverage, aligned_entities_years)

![chart_type_variant](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_197edac0a06115c8.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_00109c3567d9a5e2.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_50aafb1cc36ccb16.png)

Charts: `c_197edac0a06115c8` (chart_type_variant), `c_00109c3567d9a5e2` (entity_split), `c_50aafb1cc36ccb16` (entity_split)

## E34 · wdi_v1_bridge · entity_split / invalid

**Q:** In 2020, how large was the female-minus-male gap in unemployment rate for Lebanon, in percentage points?  
Operation: `difference_ratio` · oracle: **invalid** (missing_required_entity)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_f58569ee194858ad.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_cd79106d2dd638c9.png)

Charts: `c_f58569ee194858ad` (original), `c_cd79106d2dd638c9` (entity_split)

## E35 · wdi_v1_bridge · entity_split / invalid

**Q:** What was the difference between female and male labor force participation rate in Cuba in 2020 (female minus male), in percentage points?  
Operation: `difference_ratio` · oracle: **invalid** (missing_required_entity)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_678f76c001fbc0c4.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_4986edff4a5fa994.png)

Charts: `c_678f76c001fbc0c4` (original), `c_4986edff4a5fa994` (entity_split)

## E36 · wdi_v1_bridge · entity_split / invalid

**Q:** What was the difference between female and male life expectancy at birth in Andorra in 2020 (female minus male), in years?  
Operation: `difference_ratio` · oracle: **invalid** (missing_required_entity)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_47f1ac21c8f4f87a.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_aaeb3e0bf6ee2c2f.png)

Charts: `c_47f1ac21c8f4f87a` (original), `c_aaeb3e0bf6ee2c2f` (entity_split)

## E37 · wdi_v1_bridge · index_normalize / invalid

**Q:** What was the difference between female and male life expectancy at birth in El Salvador in 2020 (female minus male), in years?  
Operation: `difference_ratio` · oracle: **invalid** (normalized_vs_absolute_no_base)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_edc3b6b1ec5eda02.png)
![index_normalize](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_ee993e22c47bea75.png)

Charts: `c_edc3b6b1ec5eda02` (original), `c_ee993e22c47bea75` (index_normalize)

## E38 · wdi_v1_bridge · index_normalize / invalid

**Q:** Which country among Barbados, Netherlands and Peru had the largest female-to-male ratio of unemployment rate in 2020?  
Operation: `difference_ratio` · oracle: **invalid** (conflicting_values, normalized_series_in_union)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_61baa8e078b95a44.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_9b07d6128706968a.png)
![index_normalize](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_20ea0a8aab6a473e.png)

Charts: `c_61baa8e078b95a44` (original), `c_9b07d6128706968a` (entity_split), `c_20ea0a8aab6a473e` (index_normalize)

## E39 · wdi_v1_bridge · index_normalize / invalid

**Q:** Which country among Cuba, Mauritius and Nepal had the smallest female-minus-male gap in labor force participation rate in 2019?  
Operation: `difference_ratio` · oracle: **invalid** (conflicting_values, normalized_series_in_union)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_678f76c001fbc0c4.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_4986edff4a5fa994.png)
![index_normalize](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_34cc72a6af045c55.png)

Charts: `c_678f76c001fbc0c4` (original), `c_4986edff4a5fa994` (entity_split), `c_34cc72a6af045c55` (index_normalize)

## E40 · wdi_v1_bridge · index_normalize / valid

**Q:** Which had the larger percentage change from 2016 to 2020 in Costa Rica: female or male life expectancy at birth?  
Operation: `trend_alignment` · oracle: **valid** (aligned_entities_years, converted_normalization_ignored_scale_invariant)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_064bd560313fac72.png)
![index_normalize](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_701577575a90c466.png)

Charts: `c_064bd560313fac72` (original), `c_701577575a90c466` (index_normalize)

## E41 · wdi_v1_bridge · index_normalize / valid

**Q:** Between 2016 and 2020, did female or male unemployment rate in Malawi grow by a larger percentage?  
Operation: `trend_alignment` · oracle: **valid** (aligned_entities_years, converted_normalization_ignored_scale_invariant)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_c12f183c7d42f7c1.png)
![index_normalize](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_054d32c2afafb578.png)

Charts: `c_c12f183c7d42f7c1` (original), `c_054d32c2afafb578` (index_normalize)

## E42 · wdi_v1_bridge · index_normalize / valid

**Q:** Between 2016 and 2020, did female or male unemployment rate in Turkmenistan grow by a larger percentage?  
Operation: `trend_alignment` · oracle: **valid** (aligned_entities_years, converted_normalization_ignored_scale_invariant)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_11cbfade0803c605.png)
![index_normalize](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_140c173ad97acb54.png)

Charts: `c_11cbfade0803c605` (original), `c_140c173ad97acb54` (index_normalize)

## E43 · wdi_v1_bridge · log_display / valid

**Q:** Between 2016 and 2020, did female or male life expectancy at birth in El Salvador grow by a larger percentage?  
Operation: `trend_alignment` · oracle: **valid** (aligned_entities_years)

![log_display](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_51e7df3909fe9e1d.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_50aafb1cc36ccb16.png)

Charts: `c_51e7df3909fe9e1d` (log_display), `c_50aafb1cc36ccb16` (entity_split)

## E44 · wdi_v1_bridge · log_display / valid

**Q:** In 2020, was female or male unemployment rate higher in Iraq?  
Operation: `aligned_comparison` · oracle: **valid** (aligned_entities_years)

![log_display](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_54387b96d73d7eac.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_cd79106d2dd638c9.png)

Charts: `c_54387b96d73d7eac` (log_display), `c_cd79106d2dd638c9` (entity_split)

## E45 · wdi_v1_bridge · log_display / valid

**Q:** Between 2016 and 2020, did female or male labor force participation rate in Austria grow by a larger percentage?  
Operation: `trend_alignment` · oracle: **valid** (aligned_entities_years)

![log_display](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_712adf99bf4e33f0.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_9e03c90c975757ee.png)

Charts: `c_712adf99bf4e33f0` (log_display), `c_9e03c90c975757ee` (entity_split)

## E46 · wdi_v1_bridge · measure_swap / invalid

**Q:** In 2020, which of Costa Rica, Kazakhstan and North Macedonia had the highest ratio of female to male unemployment rate?  
Operation: `difference_ratio` · oracle: **invalid** (measure_definition_mismatch)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_dfd71e8f05dfd33a.png)
![measure_swap](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_555632202e23d67d.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_cb28a46572ce0d98.png)

Charts: `c_dfd71e8f05dfd33a` (original), `c_555632202e23d67d` (measure_swap), `c_cb28a46572ce0d98` (entity_split)

## E47 · wdi_v1_bridge · measure_swap / invalid

**Q:** Between 2016 and 2020, did female or male life expectancy at birth in San Marino grow by a larger percentage?  
Operation: `trend_alignment` · oracle: **invalid** (measure_definition_mismatch)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_edc3b6b1ec5eda02.png)
![measure_swap](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_e622ceba96544095.png)

Charts: `c_edc3b6b1ec5eda02` (original), `c_e622ceba96544095` (measure_swap)

## E48 · wdi_v1_bridge · measure_swap / invalid

**Q:** Which had the larger percentage change from 2016 to 2020 in Eritrea: female or male labor force participation rate?  
Operation: `trend_alignment` · oracle: **invalid** (measure_definition_mismatch)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_7ed1e552fe0856d2.png)
![measure_swap](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_1f3ca7f095b14d38.png)

Charts: `c_7ed1e552fe0856d2` (original), `c_1f3ca7f095b14d38` (measure_swap)

## E49 · wdi_v1_bridge · time_slice / invalid

**Q:** Which was greater in San Marino in 2020: female life expectancy at birth or male life expectancy at birth?  
Operation: `aligned_comparison` · oracle: **invalid** (missing_required_year)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_edc3b6b1ec5eda02.png)
![time_slice](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_6111d4358452e23e.png)

Charts: `c_edc3b6b1ec5eda02` (original), `c_6111d4358452e23e` (time_slice)

## E50 · wdi_v1_bridge · time_slice / invalid

**Q:** In 2020, which of Barbados, Costa Rica and Denmark showed the biggest difference between female and male life expectancy at birth (female minus male)?  
Operation: `difference_ratio` · oracle: **invalid** (missing_required_year)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_064bd560313fac72.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_33a8533f37a17e5f.png)
![time_slice](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_9d4fd98fdc59abd6.png)

Charts: `c_064bd560313fac72` (original), `c_33a8533f37a17e5f` (entity_split), `c_9d4fd98fdc59abd6` (time_slice)

## E51 · wdi_v1_bridge · time_slice / invalid

**Q:** Which country among Belgium, Malawi and Tajikistan had the smallest female-minus-male gap in unemployment rate in 2019?  
Operation: `difference_ratio` · oracle: **invalid** (missing_required_year)

![original](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_c12f183c7d42f7c1.png)
![entity_split](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_0420c0999ed25e9f.png)
![time_slice](/scratch/wjalal/chord/data/datasets/chartlake_lite_wdi_v1_bridge/charts/c_b2db532e93346b73.png)

Charts: `c_c12f183c7d42f7c1` (original), `c_0420c0999ed25e9f` (entity_split), `c_b2db532e93346b73` (time_slice)

