/**
 * app.js
 * Composition root for the MAP0201 Academic Portfolio Website.
 */
import { NavigationController } from './navigation.js';
import { InteractionController } from './interactions.js';

document.addEventListener('DOMContentLoaded', () => {
    const navigation = new NavigationController();
    const interactions = new InteractionController();

    navigation.init();
    interactions.init();
});