<script setup>
import { reactive } from "vue";

defineProps({ sources: { type: Array, default: () => [] }, cited: { type: Array, default: () => [] } });
const open = reactive(new Set());
</script>

<template>
  <ol class="sources">
    <li v-for="s in sources" :id="`source-${s.position}`" :key="s.chunk_id"
        :class="{ cited: cited.includes(s.position), open: open.has(s.chunk_id) }">
      <div class="source-head"><b>[{{ s.position }}] {{ s.source }}</b><span>{{ s.chunk_id.slice(0, 8) }}</span></div>
      <div class="source-text">{{ s.text }}</div>
      <button class="toggle" type="button"
              @click="open.has(s.chunk_id) ? open.delete(s.chunk_id) : open.add(s.chunk_id)">
        {{ open.has(s.chunk_id) ? "свернуть" : "показать целиком" }}
      </button>
    </li>
  </ol>
</template>
