<script lang="ts">
  import { onDestroy, onMount } from 'svelte';
  import * as echarts from 'echarts';

  export let option: any;
  export let height = '420px';
  export let label = 'Chart';
  export let onSelect: ((gpu: any) => void) | undefined = undefined;

  let element: HTMLDivElement;
  let chart: echarts.ECharts | null = null;
  let observer: ResizeObserver | null = null;

  onMount(() => {
    chart = echarts.init(element, undefined, { renderer: 'canvas' });
    chart.setOption(option, true);
    chart.on('click', (params: any) => {
      if (params?.data?.entry && onSelect) onSelect(params.data.entry);
      else if (params?.data?.gpu && onSelect) onSelect(params.data.gpu);
    });
    observer = new ResizeObserver(() => chart?.resize());
    observer.observe(element);
  });

  onDestroy(() => {
    observer?.disconnect();
    chart?.dispose();
    chart = null;
  });

  $: if (chart && option) {
    chart.setOption(option, true);
  }
</script>

<div class="chart" bind:this={element} style={`height:${height}`} role="img" aria-label={label}></div>

<style>
  .chart {
    width: 100%;
    min-height: 220px;
  }
</style>
